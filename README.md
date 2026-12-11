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

`h3-venv` 里的 torch 可以直接用。如果 diffusers 去读普通的 `model_index.json`，它会顺带导入 Cosmos，再导入 OpenCV，无头机器上就会缺 `libGL.so.1`。仓库根上的那份索引其实是 modular 格式，脚本会补一个 `modular_model_index.json` 的链接，避开这条导入。
