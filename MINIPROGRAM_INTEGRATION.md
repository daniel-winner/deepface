# 微信小程序活体检测接入与调整说明

面向微信小程序端。服务端契约的完整参考是仓库根目录的 [LIVENESS_INTEGRATION.md](./LIVENESS_INTEGRATION.md)
（接口参考、采集契约、阈值与调优都在那里）；本文只讲两件事：**小程序端怎么实现这三条流程**，
以及**相对旧契约（屏幕变色版，commit `772250b`）要调整什么**。对应服务端版本 commit `8525a49`。

活体检测有三条相互独立的信号，分别返回、不融合成一个分数：

| 信号 | 回答的问题 | 小程序端定位 |
| --- | --- | --- |
| 屏幕变色 flash | 脸是否随屏幕颜色变色 | 辅助（小程序相机锁不住曝光/白平衡，信号偏保守） |
| 面部动作 motion | 脸能否做出随机方向的动作 | **主流程** |
| FasNet 反欺骗 | 脸在自身光照下是否自然 | 并列信号 / 单独测试 |

## 1. 接口一览

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/liveness/challenge` | 签发 challenge（`kind`: `flash` / `motion`），返回签名 token + 色序/动作序 |
| POST | `/liveness/progress` | motion 专用：一个动作抓完立刻问服务端过没过（advisory，非最终判定） |
| POST | `/liveness/verify` | 最终判定：回传 token + 全部帧 |
| POST | `/liveness/antispoof` | **新增**：FasNet 被动反欺骗单独跑，≤30 帧 |
| GET | `/antispoof` | **新增**：FasNet 单独测试页（联调用） |
| GET | `/liveness` | 活体演示页（联调、阈值标定用） |
| GET | `/liveness/face_landmarker.task` | 浏览器端追踪权重，**小程序用不到** |

人脸核心接口（`/represent`、`/verify`、`/analyze`、`/register`、`/search`）与活体无关，
契约不变；图片可以 multipart 文件（字段 `img` / `img1` / `img2`）或 JSON（base64 / 路径 / URL）。

## 2. 通用约定（先读这几条）

1. **鉴权**：服务端设置了 `DEEPFACE_AUTH_TOKEN` 时，所有请求带 `Authorization: Bearer <token>`，
   否则 401（body `{"message": "Invalid or missing authentication token"}`）。
2. **JSON body**：`/liveness/progress`、`/liveness/verify`、`/liveness/antispoof` 只接受 JSON
   （帧是 data URL，放不进 form）。
3. **帧格式**：`data:image/jpeg;base64,...`，**必须带逗号前缀的 data URL**。服务端按逗号切分
   取后半段（`image_utils.load_image_from_base64`），传裸 base64 直接 400。
4. **分辨率与体积**：宽 ≤640、JPEG 质量 0.6~0.7 即可（演示页是 640 / 0.72）。motion medium
   一轮 4 动作 × 12 帧 ≈ 48 帧，单次 verify body 约 2~4MB；`wx.request` 建议把 timeout 调大，
   弱网下别用默认值硬扛。帧更大只会拖慢上传，判定精度不变。
5. **上传不镜像的帧**：预览可以 CSS / 组件镜像给用户看，上传的必须是摄像头原始帧。
   服务端 `sign` 定义在上传帧的图像坐标上，方向映射见 §4.3。
6. **token**：原样回传，不要解析、不要跨轮缓存。默认有效期 180 秒
   （`DEEPFACE_LIVENESS_CHALLENGE_TTL`）；服务端无状态、不记使用次数，**同一个 token 在有效期内
   可以重复 verify**（重试就用它），过期后必须重新签发。
7. **错误**：一律 400，body 为 `{"error": "…含堆栈…"}` 或 `{"exception": "…"}`。验签失败、过期、
   flash/motion token 互换、阶段/动作索引越界、帧缺失都走这里。客户端按通用文案提示，
   把 `error` 记进日志便于对齐服务端。

## 3. 三条流程

### 3.1 motion（小程序主流程）

```
小程序                                  服务端
  |  POST /liveness/challenge            |
  |  {"kind":"motion","difficulty":"medium"}
  |------------------------------------->|  actions(有序)+frames_per_action+min_hold_frames
  |  逐动作: 提示 -> 稳定700ms -> 抓帧     |
  |  POST /liveness/progress (每个动作)    |
  |------------------------------------->|  该动作过没过(advisory) + reason
  |  没过且重试<2: 重抓该动作(替换帧)       |
  |  POST /liveness/verify (全部帧)        |
  |------------------------------------->|  is_real / reject_reason / actions[] 明细
```

1. 签发：`{"kind": "motion", "difficulty": "medium"}`。响应里 `actions` 的顺序就是要用户完成的
   顺序，`frames_per_action` 是每动作建议抓帧数（medium 默认 12），`min_hold_frames` 用于理解
   判定松紧（客户端不需要自己算）。
2. 每个动作：先给用户方向提示（映射见 §4.3），留约 **700ms** 进入姿态，再按约 **180ms** 间隔抓
   `frames_per_action` 帧；**眨眼动作把间隔压到约 70ms**（眨眼只有一两百毫秒，180ms 会让它整段
   落在两帧之间，服务端看不到闭合，动作以 `not_brief` 失败）。
3. 该动作抓完立刻调 `POST /liveness/progress`，body `{"challenge", "action": <index>, "frames"}`；
   响应就是 verify 里单个动作的那份明细外加 `advisory: true`。把 `passed` / `reason` 翻成文案
   （对照表见 §6）马上显示——用户做废了一个动作时还有时间在这一轮里重做。
4. `passed=false` 且重试次数 <2：重抓该动作，**替换**该 action 索引下的全部帧（不要追加到旧帧
   后面），再问一次 progress。演示页就是重试 2 次。
5. 动作之间留 **1~1.5 秒**让用户回到中立姿态（纯粹为了用户舒服、好做下一个动作，判定不要求）。
   演示页靠本地姿态测量等"连续 3 帧静止"，小程序没有本地测量，用固定停顿代替。
   抓帧要覆盖"开始 → 到位并保持"这一段；判定只看动作有没有真的发生，
   **用户做完不回到起始姿态也照样通过**。
6. 全部动作完成后 `POST /liveness/verify`，body `{"challenge", "frames": 全部帧}`；每帧
   `{"action": <index>, "img": <data URL>}`，索引 0 起、可乱序；每个索引用**最后一次重试**的帧。
7. 响应 `is_real=false` 且 `failed_actions` 非空时，可以对这些索引补抓帧、用同一 token 再 verify
   （服务端按整条序列重判）；token 过期就重新签发一轮。

### 3.2 flash（辅助流程）

1. 签发：`{"kind": "flash"}`（可选 `num_phases`，默认 6，含 1 个中性白阶段）。响应 `colors`
   的顺序就是要显示的顺序，`frames_per_phase` 默认 5。
2. **整屏纯色**：检测期间整个屏幕铺满当前阶段颜色，其余 UI 全部隐藏或压暗——任何多余白光都会
   稀释信号。相机组件是原生组件，普通 view 盖不住它，用**全屏 cover-view 设 background-color**
   盖在相机上；相机在被盖住的情况下继续出帧。
3. 每切换一个颜色等约 **500ms**（让屏幕亮度和摄像头曝光稳定），再抓 `frames_per_phase` 帧、
   间隔约 **180ms**。
4. 小程序相机**开不了手动曝光/白平衡**（浏览器演示页靠 `applyConstraints` 锁住），自动曝光和白
   平衡会中和变色光，判定会偏保守、宁可误拒不误放。引导用户在深色房间、手动把屏幕亮度调高
   （小程序设置不了系统亮度）；条件允许时 flash 只作辅助信号。
5. 抓完统一 `POST /liveness/verify`，每帧 `{"phase": <index>, "img": <data URL>}`。

### 3.3 FasNet 单独信号（新增）

不发 challenge、不做动作校验，只回答"这张脸在自身光照下是否自然"。用于快速自检、复现攻击
样例，或作为与活体 challenge 并列的第三条信号。

1. 连拍 10~30 帧（约 200ms 间隔），或单张 `takePhoto` / 相册图片 / 视频抽帧。
2. `POST /liveness/antispoof`，body `{"frames": [...], "max_frames": min(6, 帧数)}`；
   一次最多 30 帧，超了 400。
3. 响应 `frames[]` 是逐帧明细（`is_real` / `score`），客户端可以像演示页一样逐帧画得分条；
   `frames_analyzed=0` 表示一帧里都没检出脸（脸太小、侧脸、太暗），提示重抓而不是判失败。
4. `is_real` 是多数帧投票（`frames_real * 2 >= frames_analyzed`），`antispoof_score` 是均值。

注意：被高饱和屏幕光照射的真人脸，FasNet 可能判"不自然"。**不要**把 `antispoofing.is_real`
当作活体结果的否决票；两条信号怎么 weigh 是飞涂侧的业务阈值。

## 4. 小程序端采集实现

### 4.1 相机与帧管道

- `<camera>` 组件首次使用触发 `scope.camera` 授权；`frame-size` 选 medium 或以上
  （判定要求人脸框边长 ≥80px，取景时保证人脸够大、正对镜头）。
- 推荐帧管道：`wx.createCameraContext().onCameraFrame` 拿帧回调（`width` / `height` / `data`
  像素字节流）→ 写进 canvas 2d（`ctx.createImageData` + `putImageData`，字节排布以真机实测
  为准，常见为 RGBA）→ `wx.canvasToTempFilePath({canvas, fileType: "jpg", quality})` →
  `wx.getFileSystemManager().readFile({encoding: "base64"})` → 拼 `data:image/jpeg;base64,` 前缀。
- 回调频率和字节排布随机型 / 基础库版本有差异，**接入先在目标机型实测**。眨眼需要约 70ms 的
  抓帧间隔，即回调至少 ~10fps；达不到时 blink 动作在小程序上基本必失败（`not_brief`），
  重试也救不回来，要有心理预期或把 flash / FasNet 提为主信号。
- 管道跑不通时退到逐张 `takePhoto`（每张几百毫秒）：节奏要相应放宽，且 blink 不可用。

### 4.2 体积与网络

- 单次 verify 的 body 是一次性 JSON，不能分片上传；按 §2.4 控制分辨率和质量。
- 真机域名必须是 HTTPS 且在小程序后台配了 request 合法域名；开发版可勾"不校验合法域名"。
- progress + verify 会把同一批帧测两遍（姿态测量量约两倍）；并发高时可以考虑只在本地帧数
  明显不足时调 progress，它只影响提示、不影响判定。

### 4.3 方向映射（sign）

服务端 `sign` 定义在**上传帧的图像坐标**上：`turn` 的 sign=1 表示偏航角往正方向扫
（= 鼻子朝向上传帧左边 = 用户自己的右边），sign=-1 相反；`nod` 的 sign=1 抬头、sign=-1 低头
（垂直方向不受镜像影响）；`open_mouth` / `blink` 的 sign 恒为 0，magnitude 是 0~1 开合阈值。

默认假设与浏览器演示页一致：上传不镜像的原始帧、预览镜像，于是 sign=1 在预览里显示为
"向右转头"+ 右箭头。**接入时标定一次**：签发一个 challenge，让用户朝自己右边转头并抓帧调
progress——该 turn 动作 sign=1 且通过，则默认映射成立；sign=-1 通过则把 turn 的提示方向取反。
标定只做一次，写死在客户端。

### 4.4 没有本地姿态测量

小程序里跑不了 mediapipe 浏览器版，`liveness-vision.js` 那套本地实时数字不要移植。实时反馈
的唯一来源是 `/liveness/progress`（advisory）：最终判定永远以 verify 为准，progress 说得再好
也买不来通过。提示文案宁可保守（"幅度还不够，再转一点"），不要给出本地猜的数字。

## 5. 相对旧契约（`772250b` 屏幕变色版）的调整清单

1. **新增 motion challenge**：`kind: "motion"` + `difficulty`；响应多 `actions[]`（含
   `index` / `sign` / `magnitude`）、`frames_per_action`、`min_hold_frames`。
2. **新增 `POST /liveness/progress`**：motion 专用逐动作实时反馈；flash 的 token 调它会 400。
3. **新增 `POST /liveness/antispoof`** 独立接口和 `GET /antispoof` 测试页。
4. **antispoofing 响应新增 `frames[]` 逐帧明细**：旧版只有
   `is_real` / `antispoof_score` / `frames_analyzed` / `frames_real` 聚合值；`verify` 带
   `anti_spoofing: true` 时内嵌的 `antispoofing` 键现在也带 `frames[]`。
5. **重试语义明确为"替换"**：重做某动作时用新帧替换该索引的全部帧再回传（演示页实现）；
   服务端追加和替换都收，但替换更干净——追加会把失败尝试的帧混进窗口起点，
   张嘴/眨眼的起始状态就可能被判错（`mouth_not_shut` / `eyes_not_open`）。
   旧文档"追加进同一索引"的说法仍兼容，小程序按替换做。
6. **判定规则放宽（客户端无感）**：**不再要求动作做完后回到起始姿态**——转头后停在那里、
   张嘴后一直张着都算通过，`did_not_return`、`head_tilted`、`mouth_still_open` 三个 reason
   已删除，motion 也不再因 `low_liveness_score` 拒绝（`score` 只描述动作做得多好，不是门槛）。
   仍然要求的是"动作真的发生了"：扫到幅度并稳住、张嘴窗口起点是闭着的、眨眼是睁着眼时
   短暂闭上又睁开。响应字段不变，`residual` 保留但只是参考量。
   若小程序移植过任何本地提示逻辑，按 `deepface/api/src/static/liveness-vision.js` 同步。
7. **上传上限**：`/liveness/antispoof` 一次最多 30 帧。
8. flash 契约不变：色序、`frames_per_phase`、verify 的 `{"phase", "img"}` 帧格式都照旧。

## 6. 提示文案对照

verify / progress 的 `reason`、`reject_reason` 枚举与建议文案：

| 码 | 建议文案 |
| --- | --- |
| `not_enough_frames` | 有效帧太少，请正对镜头、保证光线后重做 |
| `no_motion` | 没有检测到动作 |
| `action_not_completed` | 动作没做到位，按提示重做 |
| `no_excursion` | 幅度不够，再转/抬/睁/闭一点 |
| `not_held` | 幅度够了但没稳住，保持一下 |
| `mouth_not_open` | 嘴没张开到要求幅度 |
| `mouth_not_shut` | 窗口开始时嘴是张着的，先闭合再做 |
| `not_brief` | 眨眼不够快（抓帧间隔太大时最常见） |
| `eyes_not_shut` | 眼睛没闭到要求幅度 |
| `eyes_held_shut` | 眼睛闭太久了，眨眼是一瞬间的动作 |
| `eyes_not_open` | 整个窗口里眼睛都没有睁开过 |
| `not_enough_phases` | （flash）有效阶段太少 |
| `no_chromatic_response` | （flash）肤色没有随屏幕颜色变化 |
| `skin_does_not_track_screen` | （flash）肤色与屏幕颜色不同步 |
| `low_liveness_score` | （flash）反光得分偏低，请到光线均匀处重做 |

已删除、不再会收到的码：`did_not_return`、`head_tilted`、`mouth_still_open`，
以及 motion 的 `low_liveness_score`。小程序里如果还留着这些分支，直接删掉。

## 7. 联调自检清单

- curl 冒烟：`POST /liveness/challenge` 两种 kind 各打一次；`POST /liveness/antispoof` 用一张
  存好的正脸图打一次（期望 `frames_analyzed=1`、`is_real=true`）。
- 真机 motion：真人通过；打印照片举镜头前被拒（`no_motion`）；手机重放预录视频可能演完动作
  （motion 挡不住覆盖全部动作的录播），要靠 flash / FasNet 补——这是设计意图，不是 bug。
- progress 与最终判定一致性：progress 说通过的动作，verify 里同一索引也应通过（两边同一批帧、
  同一把尺子；差异只来自滤波的因果性，峰值差 1° 上下属正常）。
- 重试图：故意做一个废动作，确认替换帧后 progress / verify 都按新帧判。
- 服务端日志：每次拒绝会打一行逐动作的 `peak / residual / hold_frames / frames`，
  客户端报障时带上 `reject_reason` 和索引，对齐很快。
- 阈值标定向：`scripts/calibrate_motion.py` 在服务端跑，用来在部署环境重标难度阈值。

## 8. 小程序端已知局限

- 相机开不了手动曝光/白平衡 → flash 信号偏保守（§3.2.4）。
- 无本地姿态测量 → 实时反馈只有 progress 一条路，且同批帧测两遍的成本见 §4.2。
- 相机是原生组件，盖色层要用 cover-view，布局能力有限（§3.2.2）。
- 抓帧回调频率不达 ~10fps 的机型上 blink 不可用（§4.1）。
- 其余局限（打印照片 + 屏幕环境光、录播视频、无障碍场景）见 LIVENESS_INTEGRATION.md 第 9 节。