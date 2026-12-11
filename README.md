# vg-motion-distill

视频到机器人动作的数据管道。代码从这里同步到内网机器，密钥和生成结果不进仓库。

## 在内网机器上

```bash
cd /home/jovyan/h800fast/wangzekai
git clone https://github.com/wzk2239115/vg-motion-distill.git
cd vg-motion-distill
export MINIMAX_API_KEY=你的密钥
# 国内接口打不开 api.minimax.io 时：
# export MINIMAX_BASE_URL=https://api.minimaxi.com
python3 gen_video.py \
  --prompt "A person picks up the box on the table and walks forward." \
  --first-frame first.png \
  --out out/clip.mp4
```

之后更新代码：`git pull`。

`gen_video.py` 只调用 MiniMax-H3 接口，生成一段视频。第一帧用本地图片或网址。没给第一帧时按文字生成。默认 5 秒、768P、无声，并在提示词里加上固定机位。这一步不占 GPU。

当前这台机器是 8 张 RTX A6000，48GB，空闲。后面的动作提取和仿真训练再接到这个仓库，仍然保持很少的文件。
