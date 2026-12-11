# vg-motion-distill

视频到机器人动作的数据管道。代码从这里同步到内网机器，密钥和生成结果不进仓库。

视频走 360 智脑，模型名是 `minimax/MiniMax-H3`。这和 OpenCode 里那个 360 供应商是同一把密钥、同一个域名。OpenCode 用它做对话；这里用的是视频接口 `POST /v1/videos/async_generations`。

## 在内网机器上

```bash
cd /home/jovyan/h800fast/wangzekai
git clone -b cursor/minimal-h3-client-f016 https://github.com/wzk2239115/vg-motion-distill.git
cd vg-motion-distill
export API_360_KEY=你在 OpenCode 里填的 360 密钥
python3 gen_video.py \
  --prompt "A person picks up the box on the table and walks forward." \
  --first-frame first.png \
  --out out/clip.mp4
```

之后更新代码：`git pull`。

默认 5 秒、2K。第一张图是首帧，`--last-frame` 是尾帧。提示词里没有机位说明时，会补上一句固定机位。这一步不占 GPU。

当前这台机器是 8 张 RTX A6000，48GB，空闲。
