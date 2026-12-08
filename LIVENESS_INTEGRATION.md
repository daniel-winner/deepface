# 屏幕变色活体检测 接入文档

本文档面向需要把活体检测接入飞涂后端的开发者。仓库内已有一份可直接运行的演示前端
（`deepface/api/src/static/liveness.html`），飞涂自研客户端时以本文的采集契约为准。

## 1. 能力与边界

屏幕是检测期间唯一光源。服务端下发一串随机颜色，前端整页依次显示这些颜色，同时摄像头
抓帧回传；真人脸的皮肤会被屏幕光照亮，肤色随颜色同步变化，而照片、手机重放的视频、
录播画面保持自身颜色、不跟随变化。

| 攻击手段 | 反光检测 | FasNet 反欺骗 |
| --- | --- | --- |
| 静态照片 / 打印件举在镜头前 | 拦截（肤色不跟随） | 可能放行（脸是真的） |
| 手机 / 屏幕重放视频 | 拦截（自发光不跟随环境光） | 部分拦截 |
| 面具、屏幕对着脸翻拍 | 拦截 | 拦截 |
| 打印照片 + 屏幕环境光 | **拦不住**（纸面会反射屏幕光） | 互补拦截 |

两条信号相互独立、分别返回，不融合成一个分数。组合使用是推荐姿势，见第 5 节。

反光检测是纯 OpenCV / NumPy 实现，不引入模型依赖；FasNet 需要深度学习后端
（tensorflow / torch / onnxruntime 任一，onnxruntime 是 deepface 基础依赖）。

## 2. 整体流程

```
飞涂后端                     客户端（浏览器 / App）
   |  POST /liveness/challenge   |
   |---------------------------->|  返回签名色序 + token
   |                             |  整页依次显示颜色，逐阶段抓帧
   |  POST /liveness/verify      |
   |<----------------------------|  回传 token + 各阶段帧
   |  验签 -> 逐阶段测肤色 -> 三条反光信号 + 可选 FasNet
   |  返回 is_real / score / signals / reject_reason / antispoofing
```

色序由服务端随机生成并用 HMAC-SHA256 签名（无状态，不占服务端内存），
攻击者拿不到密钥就无法伪造色序或预录应答。

## 3. 接口参考

三个接口都挂在 Flask API 上（`deepface/api/src/app.py` 的 `create_app()`）。
若设置了 `DEEPFACE_AUTH_TOKEN`，所有请求需带 `Authorization: Bearer <token>`，
否则返回 401。

### 3.1 POST /liveness/challenge

请求体（JSON，可为空对象）：

| 字段 | 类型 | 默认 | 说明 |
| ---|---|---|---|
| `num_phases` | int | 6 | 阶段数，含 1 个中性白；至少 3，上限 7（调色板 6 色 + 白） |
| `frames_per_phase` | int | 5 | 建议客户端每阶段抓多少帧 |

响应 200：

```json
{
  "challenge": "eyJjIjpb...e134c934...",   // 原样回传给 verify，客户端不要解析
  "colors": [
    {"name": "magenta", "rgb": [220, 35, 220]},
    {"name": "white",   "rgb": [235, 235, 235]}
  ],
  "frames_per_phase": 5,
  "expires_at": 1796718479.37
}
```

`colors` 的顺序就是要求客户端显示的顺序。`white` 是中性锚点阶段。

### 3.2 POST /liveness/verify

只接受 JSON body（帧是 base64 data URL，放不进 form）。

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `challenge` | string | 必填 | challenge 接口返回的 token |
| `frames` | array | 必填 | `{"phase": int, "img": "data:image/jpeg;base64,..."}`，phase 为 0 起的阶段索引，可乱序、可缺阶段 |
| `detector_backend` | string | `"opencv"` | 人脸检测器，与仓库其它接口一致 |
| `min_frames_per_phase` | int | 2 | 一个阶段至少几帧检出人脸才参与分析，不足的阶段被丢弃 |
| `anti_spoofing` | bool | false | 是否附带 FasNet 独立信号 |

响应 200（反光部分）：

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
    "frames_real": 3
  }
}
```

`antispoof_score` 是 FasNet 各帧得分的均值，`is_real` 是多数帧投票结果。

错误一律 400，body 为 `{"error": "...含堆栈..."}` 或 `{"exception": "..."}`；
token 验签失败、过期、阶段索引越界、帧缺失都走这里。

### 3.3 GET /liveness

302 跳转到演示页 `/static/liveness.html`，可用于联调和阈值标定。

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
仓库刻意不提供融合分数。

## 6. 部署与配置

| 环境变量 | 作用 |
| --- | --- |
| `DEEPFACE_LIVENESS_SECRET` | 色序签名密钥。**gunicorn / 多进程部署必须所有 worker 一致**，否则 A worker 签的 challenge 到 B worker 验不过。未设置时每个进程随机生成并打告警，重启后旧 challenge 全部失效。 |
| `DEEPFACE_LIVENESS_CHALLENGE_TTL` | challenge 有效期秒数，默认 180。 |
| `DEEPFACE_AUTH_TOKEN` | 开启后所有接口需要 Bearer token。 |
| `DEEPFACE_BACKEND_ENGINE` | 指定 tensorflow / pytorch / onnx；只影响 FasNet 走哪套实现，反光检测不受影响。 |

FasNet 权重（约 3.5MB）首次使用时下载到 `~/.deepface/weights/`，离线环境需预置。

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

curl 冒烟（只验证路由与验签，verify 需要真实帧，完整请求体在演示页的网络面板里照抄）：

```bash
curl -s -X POST localhost:5005/liveness/challenge \
  -H 'Content-Type: application/json' -d '{}'
# 期望 200 + challenge/colors/frames_per_phase/expires_at；
# 用错密钥或过期 token 再打 verify，期望 400
```

单元测试（人脸检测器与 FasNet 均被 mock，不下载权重、不联网）：

```bash
pip install pytest   # 仓库的 requirements 文件不含它，make test 也依赖它
python -m pytest tests/unit/test_liveness.py -q     # 29 passed
# 或跑全量：make test
```

## 9. 已知局限

- 打印照片在屏幕环境光下会跟随变色，反光检测拦不住，需依赖 FasNet 或增加动作活体。
- 浏览器不支持手动曝光/白平衡时信号变弱，判定偏保守（宁可误拒不误放）。
- 阈值未经标定前，`is_real` 只应作为风控信号之一，不应作为唯一放行依据。