# 活体检测 接入文档（屏幕变色 + 面部动作）

本文档面向需要把活体检测接入飞涂后端的开发者。仓库内已有一份可直接运行的演示前端
（`deepface/api/src/static/liveness.html`），飞涂自研客户端时以本文的采集契约为准。

活体检测有两种互补的 challenge：

- **屏幕变色（flash）**：屏幕是检测期间唯一光源。服务端下发一串随机颜色，前端整页依次
  显示这些颜色，同时摄像头抓帧回传；真人脸的皮肤会被屏幕光照亮，肤色随颜色同步变化，
  而照片、手机重放的视频、录播画面保持自身颜色、不跟随变化。
- **面部动作（motion）**：服务端下发一串带方向的随机动作（转头、点头、张嘴、眨眼），
  前端提示用户依次完成并抓帧回传；服务端逐帧测量头部姿态与五官开合，校验动作是否真的
  做出来、做足幅度、回到起始位置。照片和打印件不会动，强光下屏幕光被冲淡时它仍然有效。

| 攻击手段 | 反光检测 | 动作检测 | FasNet 反欺骗 |
| --- | --- | --- | --- |
| 静态照片 / 打印件举在镜头前 | 拦截（肤色不跟随） | 拦截（不会动） | 可能放行（脸是真的） |
| 手机 / 屏幕重放视频 | 拦截（自发光不跟随环境光） | 部分拦截（预录视频能演完动作） | 部分拦截 |
| 面具、屏幕对着脸翻拍 | 拦截 | 拦截（面具做不出随机方向的动作） | 拦截 |
| 打印照片 + 屏幕环境光 | **拦不住**（纸面会反射屏幕光） | 拦截（纸面不会动） | 互补拦截 |

两条信号相互独立、分别返回，不融合成一个分数。组合使用是推荐姿势，见第 5 节。

反光检测是纯 OpenCV / NumPy 实现，不引入模型依赖；动作检测依赖 mediapipe 的 Tasks API
（`face_landmarker` 权重约 3MB，首次使用下载到 `~/.deepface/weights/`），FasNet 需要深度学习
后端（tensorflow / torch / onnxruntime 任一，onnxruntime 是 deepface 基础依赖）。

注意：mediapipe 1.x 移除了 legacy Solutions API，因此仓库里原有的 mediapipe **人脸检测器**
（`detector_backend="mediapipe"`）在 1.x 下不可用，会抛出带安装指引的 ImportError；动作检测
用的是 Tasks API，两者不能装在同一个 mediapipe 里共存时只能二选一。

## 2. 整体流程

```
飞涂后端                     客户端（浏览器 / App）
   |  POST /liveness/challenge   |
   |---------------------------->|  返回签名色序/动作序 + token
   |                             |  flash: 整页依次显示颜色，逐阶段抓帧
   |                             |  motion: 按提示做动作，逐动作抓帧
   |                             |          浏览器本地同步测姿态，实时给方向和幅度提示
   |  POST /liveness/progress    |
   |<----------------------------|  motion 专用：一个动作抓完就传它的帧
   |---------------------------->|  立刻返回这个动作过没过（advisory，非最终判定）
   |                             |
   |  POST /liveness/verify      |
   |<----------------------------|  回传 token + 各阶段/各动作帧
   |  验签 -> 按 token 里的 kind 分发到对应分析器
   |  返回 is_real / score / reject_reason / 明细 + 可选 antispoofing
```

色序和动作序都由服务端随机生成并用 HMAC-SHA256 签名（无状态，不占服务端内存），
攻击者拿不到密钥就无法伪造色序/动作序或预录应答。token 里带 kind 字段，
flash 的 token 拿去验 motion 会被拒绝，反之亦然。

## 3. 接口参考

下面的接口都挂在 Flask API 上（`deepface/api/src/app.py` 的 `create_app()`）。
若设置了 `DEEPFACE_AUTH_TOKEN`，所有请求需带 `Authorization: Bearer <token>`，
否则返回 401。

### 3.1 POST /liveness/challenge

请求体（JSON，可为空对象）：

| 字段 | 类型 | 默认 | 说明 |
| ---|---|---|---|
| `kind` | string | `"flash"` | `"flash"` 或 `"motion"` |
| `num_phases` | int | 6 | flash 阶段数，含 1 个中性白；至少 3，上限 7（调色板 6 色 + 白） |
| `difficulty` | string | `"medium"` | motion 难度：`easy` / `medium` / `hard`，见第 7 节 |
| `frames_per_phase` | int | flash 5 / motion 按难度 | 建议客户端每个阶段（flash）或每个动作（motion）抓多少帧 |

flash 响应 200：

```json
{
  "challenge": "eyJrIjoiZmxhc2gi...e134c934...",   // 原样回传给 verify，客户端不要解析
  "kind": "flash",
  "colors": [
    {"name": "magenta", "rgb": [220, 35, 220]},
    {"name": "white",   "rgb": [235, 235, 235]}
  ],
  "frames_per_phase": 5,
  "expires_at": 1796718479.37
}
```

`colors` 的顺序就是要求客户端显示的顺序。`white` 是中性锚点阶段。

motion 响应 200：

```json
{
  "challenge": "eyJrIjoibW90aW9uIj...9c2b1d0e...",
  "kind": "motion",
  "difficulty": "medium",
  "actions": [
    {"action": "turn",       "sign": 1,  "magnitude": 18.0, "index": 0},
    {"action": "open_mouth", "sign": 0,  "magnitude": 0.55, "index": 1},
    {"action": "nod",        "sign": -1, "magnitude": 18.0, "index": 2},
    {"action": "blink",      "sign": 0,  "magnitude": 0.35, "index": 3}
  ],
  "frames_per_action": 12,
  "min_hold_frames": 2,
  "expires_at": 1796718479.37
}
```

`actions` 的顺序就是要用户完成的顺序。`sign` 和 `magnitude` 定义在**上传帧的图像坐标**里：
`turn` 的 sign=1 表示偏航角要往正方向扫过 `magnitude` 度（等于鼻子朝向上传帧的左边，
即用户自己的右边），sign=-1 相反；`nod` 同理作用在俯仰角上（sign=1 抬头）。
`open_mouth` / `blink` 的 `magnitude` 是开合阈值（0~1），sign 恒为 0。
方向怎么映射到用户看得见的提示，见第 4 节。

`min_hold_frames` 是"连续多少帧满足幅度才算稳住"，和 `difficulty` 一起决定判定松紧。
它随 challenge 一起下发，是为了让前端的实时提示和最终判定用同一把尺子——前端不该自己
猜一个保持帧数，否则提示说"稳住了"而服务端判 `not_held`。

### 3.2 POST /liveness/verify

只接受 JSON body（帧是 base64 data URL，放不进 form）。

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `challenge` | string | 必填 | challenge 接口返回的 token，决定走哪个分析器 |
| `frames` | array | 必填 | flash 为 `{"phase": int, "img": ...}`，motion 为 `{"action": int, "img": ...}`；索引 0 起，可乱序、可缺；**重试时把新帧追加进同一索引即可** |
| `detector_backend` | string | `"opencv"` | 人脸检测器，只影响 FasNet；两种活体本身都不用它 |
| `min_frames_per_phase` | int | 2 | flash 一个阶段至少几帧检出人脸才参与分析 |
| `anti_spoofing` | bool | false | 是否附带 FasNet 独立信号 |

flash 响应 200（反光部分）：

```json
{
  "is_real": true,
  "score": 0.9902,
  "signals": {
    "chroma_agreement": 0.9783,
    "chroma_swing": 1.0933,
    "dominant_agreement": 1.0
  },
  "reject_reason": null,
  "detector_backend": "opencv",
  "phases_used": 6,
  "phases": [
    {
      "color_name": "green",
      "color": [35, 220, 35],
      "frames_received": 5,
      "frames_used": 5,
      "clipped_ratio": 0.0,
      "skin_rgb": [59.06, 115.8, 18.28],
      "skin_chromaticity": [0.3058, 0.5996, 0.0946]
    }
  ]
}
```

`anti_spoofing: true` 时额外多一个独立键，**不会**改动上面的任何字段：

```json
{
  "antispoofing": {
    "is_real": true,
    "antispoof_score": 0.9182,
    "frames_analyzed": 3,
    "frames_real": 3,
    "frames": [
      {"is_real": true, "score": 0.9312},
      {"is_real": true, "score": 0.9044},
      {"is_real": true, "score": 0.9190}
    ]
  }
}
```

`antispoof_score` 是 FasNet 各帧得分的均值，`is_real` 是多数帧投票结果，
`frames` 是按分析顺序的逐帧明细（结构与 3.6 的响应相同），客户端可以逐帧展示得分。

motion 响应 200：

```json
{
  "is_real": true,
  "score": 0.8441,
  "reject_reason": null,
  "failed_actions": [],
  "actions_used": 4,
  "actions_requested": 4,
  "difficulty": "medium",
  "actions": [
    {
      "index": 0,
      "action": "turn",
      "sign": 1,
      "magnitude": 18.0,
      "frames_received": 12,
      "frames_used": 12,
      "passed": true,
      "reason": null,
      "score": 0.826,
      "peak": 25.93,
      "residual": 0.05,
      "hold_frames": 4
    }
  ]
}
```

`peak` 是该动作实测到的幅度（turn/nod 为度，open_mouth/blink 为 0~1 的开合度），
`residual` 只是参考值：窗口结束时离起始姿态还差多少，**不参与判定**——转过头后停在
那里的人，和转过去又转回来的人，移动量一样大，照片两者都做不到。
`hold_frames` 是连续满足幅度的帧数。`score` 描述动作做得有多好（幅度 0.7 + 保持 0.3），
同样**不作为门槛**，`is_real` 只看每个动作有没有做到位。
`failed_actions` 列出没通过的动作及原因，客户端可以只重做这些动作再 verify 一次
（新帧追加进同一 `action` 索引，服务端按整条序列重新判定，不需要新 token）。

motion 的 `reject_reason` 枚举：`not_enough_frames`（有效帧太少，测不了）、
`no_motion`（完全没有动作，照片的最强信号）、`action_not_completed`（动了但没做到位）。
单动作的 `reason` 更细：`no_excursion`（没扫到要求的幅度）、`not_held`（扫到了但没稳住）、
`mouth_not_open`、`mouth_not_shut`（窗口开始时嘴就是张开的，不算做过这个动作）、
`not_brief`（眼睛闭得太久）、`eyes_not_shut`（没闭到位）、`eyes_held_shut`、
`eyes_not_open`（整个窗口里眼睛都没睁开过）。判定只问"这个动作有没有真的发生"，
不再要求做完回到起始姿态。

错误一律 400，body 为 `{"error": "...含堆栈..."}` 或 `{"exception": "..."}`；
token 验签失败、过期、kind 不匹配、阶段/动作索引越界、帧缺失都走这里。

### 3.3 POST /liveness/progress

motion 专用。一个动作的帧抓完就立刻上传，让服务端在**还有时间补救**的当下告诉用户这个
动作过没过，而不是等整轮做完再一次性揭晓。flash 没有对应的接口：它是一条跨所有阶段的
色序，单独一个阶段的前缀说明不了任何事。

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `challenge` | string | 必填 | challenge 接口返回的 token |
| `action` | int | 必填 | 要问的是第几个动作（`actions[].index`） |
| `frames` | array | 必填 | 这个动作的帧，格式同 verify：`{"action": int, "img": ...}` |

响应 200 就是 verify 里单个动作的那份明细，外加一个 `advisory` 标记：

```json
{
  "advisory": true,
  "index": 0,
  "action": "turn",
  "sign": 1,
  "magnitude": 18.0,
  "frames_received": 12,
  "frames_used": 12,
  "passed": false,
  "reason": "no_excursion",
  "score": 0.0,
  "peak": 0.275,
  "residual": 2.453,
  "hold_frames": 0
}
```

**这个结果不能用来"刷"通过**：`advisory: true` 的意思是它只是反馈。最终的
`/liveness/verify` 会把所有帧重新测一遍、自己下判定，progress 说得再好也不会影响它。
前端拿它做提示就够了。

拿 flash 的 token 来问 progress 会返回 400，body 的 `error` 里点明这个 token 不是
motion 的。token 验签失败、过期、动作索引越界、该动作一帧都没有，同样走 400。

### 3.4 GET /liveness/face_landmarker.task

把服务端自己已经下载好的 `face_landmarker` 权重发给前端，让演示页的浏览器端追踪不必
再去外部主机取一个服务端手里就有的文件。权重还没下载时返回 404，前端应回退到
mediapipe 官方地址。

### 3.5 GET /liveness

302 跳转到演示页 `/static/liveness.html`，可用于联调和阈值标定。

### 3.6 POST /liveness/antispoof

FasNet 被动反欺骗信号单独跑：不发 challenge、不做动作校验，只回答"这张脸在自身光照下
是否自然"。用来对着真人、照片、屏幕重放、录播做测试，或作为与活体 challenge 并列的
第三条信号。只接受 JSON body。

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `frames` | array | 必填 | base64 data URL，按抓取顺序；一次最多 30 帧 |
| `detector_backend` | string | `"opencv"` | 人脸检测器，只用于在帧里定位脸 |
| `max_frames` | int | 3 | FasNet 实际打分的帧数，均匀分布在上传帧里 |

响应 200：

```json
{
  "is_real": true,
  "antispoof_score": 0.9182,
  "frames_analyzed": 3,
  "frames_real": 3,
  "frames": [
    {"is_real": true, "score": 0.9312}
  ]
}
```

`frames` 每被打分帧一条、按分析顺序；一帧里都没检出脸时 `frames_analyzed` 为 0、
`frames` 为空数组、`is_real` 为 false（脸太小、侧脸、太暗都会这样，应提示重抓）。
超过 30 帧、空 `frames` 都是 400。

### 3.7 GET /antispoof

302 跳转到独立测试页 `/static/antispoof.html`：摄像头连拍、或从相册选图片 / 视频抽帧，
单独跑 FasNet 信号并逐帧展示得分。联调和复现攻击样例用。

## 4. 客户端采集契约（自研前端必读）

演示页是最小参考实现，自研客户端必须满足：

1. **整页纯色**：检测期间整个 viewport 铺满当前阶段颜色（`position: fixed; inset: 0`
   的高层元素即可），页面其余亮色元素全部隐藏或压暗——任何多余白光都会稀释信号。
2. **阶段停留**：切换颜色后等待约 500ms 再抓帧，让屏幕亮度和摄像头曝光稳定下来。
3. **抓帧**：每阶段抓 `frames_per_phase` 帧，间隔约 180ms；分辨率缩到宽 640 左右、
   JPEG 质量 0.7 左右即可，帧太大只会拖慢上传。上传普通 RGB JPEG data URL 即可，
   服务端内部按 BGR 处理，客户端不需要做任何色彩空间转换。
4. **锁定摄像头控制（强烈建议）**：尝试
   `track.applyConstraints({advanced: [{exposureMode: "manual", whiteBalanceMode: "manual"}]})`，
   失败再退回 `colorTemperature` 固定值。浏览器不支持时（如 Firefox）自动曝光/白平衡
   会把变色光中和掉，判定会偏保守，应在 UI 上提示用户。
5. **人脸占比**：人脸框边长小于 80px 的阶段会被丢弃（`min_face_size`），
   取景时保证人脸足够大、正对摄像头。
6. **环境**：深色房间、屏幕亮度调高。反光信号靠屏幕光压过环境光。

动作检测（motion）另有几条：

7. **上传不镜像的帧**：预览可以 CSS 镜像给用户看，但 `canvas.drawImage(video)` 抓到的
   原始帧必须原样上传。服务端的 sign 定义在上传帧的图像坐标上，预览镜像不影响它。
8. **方向映射**：上传帧里 yaw>0 等于鼻子朝向图像左、即用户自己的右边；预览是镜像的，
   所以 sign=1 在预览里显示为"向右转头"+ 右箭头，sign=-1 为左；nod 的 sign=1 抬头、
   sign=-1 低头（垂直方向不受镜像影响）。自研前端按这个映射画提示即可，不需要标定。
9. **动作节奏**：每个动作先留约 700ms 让用户进入姿态，再按约 180ms 间隔抓
   `frames_per_action` 帧。判定只看动作有没有发生，不要求做完后回到起始姿态，所以
   帧要覆盖"开始 → 到位并保持"这一段；用户做完不回去也照样通过。
   **眨眼除外**：眨眼只有一两百毫秒，180ms 的间隔会让它整段落在两帧之间，服务端根本没
   看到闭合，动作就会以 `not_brief` 失败。抓眨眼时把间隔压到 70ms 左右。
10. **重试**：verify 返回的 `failed_actions` 非空时，可以对这些 `action` 索引补抓帧并
    追加进同一索引重新 verify；token 不变，服务端按整条序列重判。
11. **逐动作回传**：每个动作抓完就调一次 `/liveness/progress`（见 3.3），把服务端的结论
    马上显示出来。用户做废了一个动作时，还有时间在这一轮里重做，而不是等整轮结束才发现。
12. **浏览器端实时测量（建议）**：在浏览器里同步测一份姿态，才能给出"往右一点""幅度够了"
    "稳住"这类即时提示，而不是只有一个帧计数器。用 `@mediapipe/tasks-vision` 的
    `FaceLandmarker`（`runningMode: "VIDEO"`、`numFaces: 1`、
    `outputFaceBlendshapes` 和 `outputFacialTransformationMatrixes` 都要开）即可，权重可以
    从 `/liveness/face_landmarker.task` 取。演示页的实现见
    `deepface/api/src/static/liveness-vision.js`。

    两点必须注意，否则前端提示会和服务端判定打架：

    - **喂给提示的必须是即将上传的那批帧**，不是更密的采样。两边用的是同一批数据，数字
      才可能对得上；否则浏览器说"够了"而服务端判 `no_excursion`，用户只会更困惑。
    - **浏览器和 python 两个 mediapipe 运行时给出的姿态矩阵互为转置**。同一张图，两边的
      478 个 landmark 逐个对得上，但矩阵的行列是反的，直接套同一个欧拉角公式会让三个角度
      全部变号——提示就会把用户往服务端要拒绝的方向上引。`liveness-vision.js` 里是反着读
      的，自研前端照做即可。
    - 实时提示是**因果**的（只看已经到的帧），服务端判定用的是**居中**中值滤波，所以两边
      的峰值会差 1° 上下。这是刻意的：提示宁可略保守，也不要给出一个最终不成立的数字。
      最终判定永远以 verify 为准。

## 5. 两条独立信号怎么组合

反光检测回答"脸是否随屏幕变色"（主动），FasNet 回答"这张脸在自身光照下是否自然"
（被动）。二者度量对象不同，**允许且经常不一致**，这是设计意图而非 bug：

| 反光 | FasNet | 典型解释 | 建议 |
| --- | --- | --- | --- |
| 通过 | 通过 | 真人、环境正常 | 放行 |
| 通过 | 拒绝 | 脸在变色但光照 unnatural，或 FasNet 误判 | 复核 / 加验 |
| 拒绝 | 通过 | 脸是真的但不跟屏幕（照片举在镜头前） | 拦截 |
| 拒绝 | 拒绝 | 高置信攻击 | 拦截 |

注意第二行：被高饱和屏幕光照射的真人脸，FasNet 有可能判"不自然"。因此**不要**把
`antispoofing.is_real` 当作反光结果的否决票；要融合也应由飞涂侧按自己的业务阈值做，
仓库刻意不提供融合分数。想在不走 challenge 的情况下单独测这条信号，用
`POST /liveness/antispoof`（3.6）或演示页 `/antispoof`（3.7）。

动作检测是第三条独立信号，回答"脸能不能做出随机方向的动作"。它和反光检测的取舍：

| 场景 | 反光 | 动作 | 建议 |
| --- | --- | --- | --- |
| 强光 / 户外，屏幕光被冲淡 | 偏保守甚至误拒 | 不受环境光影响 | 以动作为主 |
| 用户不便做动作（无障碍、婴幼儿） | 可用 | 不可用 | 以反光为主 |
| 打印照片 + 屏幕环境光 | 拦不住 | 拦截 | 二者任一即可 |

两次 challenge 各自独立签名、各自 verify，飞涂侧可以按场景选一种，也可以先后都跑；
仓库不提供一个"合并后的活体分数"，就是为了让飞涂自己决定权重。

## 6. 部署与配置

| 环境变量 | 作用 |
| --- | --- |
| `DEEPFACE_LIVENESS_SECRET` | 色序签名密钥。**gunicorn / 多进程部署必须所有 worker 一致**，否则 A worker 签的 challenge 到 B worker 验不过。未设置时每个进程随机生成并打告警，重启后旧 challenge 全部失效。 |
| `DEEPFACE_LIVENESS_CHALLENGE_TTL` | challenge 有效期秒数，默认 180。 |
| `DEEPFACE_AUTH_TOKEN` | 开启后所有接口需要 Bearer token。 |
| `DEEPFACE_BACKEND_ENGINE` | 指定 tensorflow / pytorch / onnx；只影响 FasNet 走哪套实现，反光检测不受影响。 |

FasNet 权重（约 3.5MB）首次使用时下载到 `~/.deepface/weights/`，离线环境需预置。
动作检测的 `face_landmarker.task`（约 3MB）同样走 `~/.deepface/weights/`，离线环境需预置。

mediapipe 不在仓库的 requirements 里（它是可选检测器），启用动作检测需要：

```bash
pip install 'mediapipe>=0.10.30'   # Tasks API 在 1.x 上最稳；0.10.x 的部分版本与 numpy 2 冲突
```

装好 mediapipe 1.x 后，仓库原有的 `detector_backend="mediapipe"`（legacy Solutions API）
会抛出带安装指引的 ImportError，这是已知取舍，见第 1 节。

challenge 是无状态签名令牌，服务端不存会话，因此横向扩容、重启、多 worker 都不影响
校验；安全边界完全落在密钥保管上。

## 7. 阈值与调优

`deepface/modules/liveness.py` 的 `LIVENESS_THRESHOLDS` 是**起点值，不是标定值**，
上线前必须用自己的真人 / 攻击样本重标：

| 键 | 默认 | 含义 |
| --- | --- | --- |
| `chroma_agreement` | 0.30 | 皮肤色度变化与屏幕色度变化的逐通道相关性均值 |
| `chroma_swing` | 0.10 | 皮肤各通道跨阶段相对摆幅均值；低于它直接判 `no_chromatic_response` |
| `dominant_agreement` | 0.50 | 彩色阶段中皮肤主色通道与屏幕主色通道吻合的比例 |
| `score` | 0.50 | 加权总分下限（权重 0.45 / 0.35 / 0.20） |

调优时不要只看 `is_real`：响应里的 `phases[]` 给出每个阶段的屏幕颜色、实测肤色、
有效帧数和过曝比例（`clipped_ratio`），`signals` 给出三条子信号。典型排查：

- `clipped_ratio` 高：屏幕颜色太亮或曝光没锁住，通道削顶后没有色度信息，先修采集。
- `frames_used` 远小于 `frames_received`：人脸太小或侧脸，检测器丢阶段。
- `chroma_swing` 低但 `chroma_agreement` 高：环境光太强压过了屏幕光。
- 真人被 `skin_does_not_track_screen` 拒绝：多半是自动白平衡在中和颜色，检查第 4 节第 4 条。

`reject_reason` 枚举：`not_enough_phases`、`no_chromatic_response`、
`skin_does_not_track_screen`、`low_liveness_score`。

动作检测的阈值在 `deepface/modules/motion.py` 的 `MOTION_DIFFICULTIES`，同样是起点值：

| 键 | easy | medium | hard | 含义 |
| ---|---|---|---|---|
| `num_actions` | 3 | 4 | 5 | 一次 challenge 考几个动作 |
| `angle` | 8° | 12° | 18° | turn / nod 必须扫过的角度 |
| `jaw_open` | 0.38 | 0.45 | 0.52 | 张嘴的开口度下限（必须高于 `MOUTH_SHUT` 0.30） |
| `eye_dip` | 0.45 | 0.45 | 0.38 | 眨眼时眼睛必须闭合到的开合度；数值越大越宽松 |
| `min_hold_frames` | 2 | 2 | 3 | 连续满足幅度的帧数，防单帧抖动 |
| `frames_per_action` | 10 | 12 | 14 | 建议每动作抓帧数 |

标定用 `scripts/calibrate_motion.py`：对着摄像头跑若干次真实 challenge，打印每个动作的
`peak / residual / hold_frames / score`，并把通过与未通过两组的取值范围分开列出来。
阈值要落在两组之间才有区分度；落不进去就说明你的摄像头/光照下需要调。
`residual` 和 `score` 只是参考量，判定不依赖它们，调参时盯 `peak` 与 `hold_frames`。

```bash
PYTHONPATH=. python scripts/calibrate_motion.py --trials 5 --difficulty medium
```

## 8. 本地验证

在仓库根目录执行（`create_app` 的 static 目录按包路径解析，与 cwd 无关）：

```bash
pip install -r requirements_base.txt -r requirements_api.txt
export DEEPFACE_LIVENESS_SECRET=$(python -c 'import secrets;print(secrets.token_urlsafe(32))')
python -c 'from deepface.api.src.app import create_app; create_app().run(host="127.0.0.1", port=5005)'
# 浏览器打开 http://127.0.0.1:5005/liveness
```

macOS 上 5000 端口常被 AirPlay 接收器占用，所以这里用 5005。摄像头页面要求安全上下文，
`127.0.0.1` / `localhost` 可直接用，局域网 IP 需自行配 HTTPS。

curl 冒烟（只验证路由与验签，verify 和 progress 需要真实帧，完整请求体在演示页的网络
面板里照抄）：

```bash
curl -s -X POST localhost:5005/liveness/challenge \
  -H 'Content-Type: application/json' -d '{}'
# 期望 200 + challenge/colors/frames_per_phase/expires_at；
# 用错密钥或过期 token 再打 verify，期望 400

curl -s -X POST localhost:5005/liveness/challenge \
  -H 'Content-Type: application/json' -d '{"kind":"motion","difficulty":"easy"}'
# 期望 200 + kind/difficulty/actions/frames_per_action/min_hold_frames/expires_at

curl -s -o /dev/null -w '%{http_code}\n' localhost:5005/liveness/face_landmarker.task
# 权重已下载则 200，否则 404（前端应回退到 mediapipe 官方地址）
```

演示页的浏览器端追踪要从 CDN 取 `@mediapipe/tasks-vision` 的 wasm（约几 MB），
`liveness-vision.js` 里按顺序试了三个镜像。取不到时页面不会报错，只是退回"只在最后
统一判定"，并在提示条里说明实时提示不可用——所以离线环境验证动作检测时，看到没有实时
数字先别怀疑判定逻辑。

单元测试（人脸检测器与 FasNet 均被 mock，不下载权重、不联网）：

```bash
pip install pytest   # 仓库的 requirements 文件不含它，make test 也依赖它
python -m pytest tests/unit/test_liveness.py tests/unit/test_motion_liveness.py -q
# 或跑全量：make test
```

两个测试文件都不下载权重、不联网：反光的检测器与 FasNet 被 mock，动作检测的
`extract_pose` 被换成按脚本喂合成姿态序列的桩，所以测的是判定逻辑本身。

## 9. 已知局限

- 打印照片在屏幕环境光下会跟随变色，反光检测拦不住；动作检测能拦（纸面不会动）。
- 浏览器不支持手动曝光/白平衡时信号变弱，判定偏保守（宁可误拒不误放）。
- 动作检测挡不住一段**预先录好、覆盖全部动作**的演示视频：动作的方向和顺序是随机的，
  但录播者可以照着任意一次 challenge 演一遍。这类攻击要靠 FasNet 或反光检测补。
- 动作检测要求用户配合做动作，对无障碍场景不友好；这类用户应走反光或 FasNet。
- 阈值未经标定前，`is_real` 只应作为风控信号之一，不应作为唯一放行依据。
- 逐动作调 `/liveness/progress` 会让同一批帧被测两遍（progress 一遍、verify 一遍），
  一次 motion challenge 的姿态测量量大约是只调 verify 的两倍。帧数多或并发高时，可以
  只在客户端本地测出"明显没做到位"时才调 progress，或者干脆不调——它只影响提示，不影响判定。