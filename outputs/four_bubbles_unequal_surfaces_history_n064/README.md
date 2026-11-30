# Two-panel meeting animation

`surfaces_and_history.gif` shows the checked 3D detected surfaces beside the observed group history, with the Mach and density histograms omitted. All 17 saved events play at one frame per second. Colors, cutaway, camera and temporal relationship availability follow the original four-panel animation. No physical data or tracking decisions are changed.

Render from the existing checked meshes:

```sh
python -m experiments.wind_bubble.animate_surfaces_and_history \
  --root outputs/four_bubbles_unequal_iwr_compgpu2_n064 \
  --display-dir outputs/four_bubbles_unequal_display_n064 \
  --output-dir outputs/four_bubbles_unequal_surfaces_history_n064
```

Use a fresh output directory when rerunning. `verification.json` records checked input hashes, frame order and timing, and relationship visibility. The GIF is used on slide 3 of the 30 November meeting deck; its legend is native slide text.
