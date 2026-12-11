# vg-motion-distill

视频从本机的 MiniMax-H3 权重生成，不走 360，也不走外网。

模型目录默认是仓库旁边的 `../MiniMax-H3`。这台机器上就是 `/home/jovyan/exploitgym/MiniMax-H3`。换目录时设置 `MINIMAX_H3_PATH`。

开源权重大约是 768p，不是 2K。Transformer 和文本编码器各约 62GB，一张 48GB 的 A6000 放不下，脚本把权重放在内存里，用到时再送到 GPU。

```bash
cd /home/jovyan/exploitgym/vg-motion-distill
../h3-venv/bin/python gen_video.py \
  --prompt "A person picks up the box on the table and walks forward." \
  --out out/clip.mp4
```

默认 5 秒、960×544。有首帧再加 `--first-frame 图片路径`，尾帧用 `--last-frame`。完整画幅是 `--width 1344 --height 768`。

索引里的组件路径写的是 Hugging Face 仓库名。脚本会改成本机目录，并在根目录和 `FL2VA/` 里找 `text_encoder`、`vae`（或 `visual_vae`）、`transformer`。
