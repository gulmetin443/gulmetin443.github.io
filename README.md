# gulmetin443.github.io

Portfolio site of Metin Gul, mechanical engineer: https://gulmetin443.github.io

A three.js scene of the argoggle concept goggle on the Loveland ski area in Colorado. Terrain, sky and lighting were built and baked in Blender from public elevation data (Mapzen terrain tiles, USGS 3DEP). Trails and lifts © OpenStreetMap contributors (ODbL).

The picture is a film rendered in Blender Cycles along the page's own camera path: 253 frames, 36 between stops, in `frames/d` (1920×1080) and `frames/m` (1024×576, phones), with each frame's camera in `assets/film.json`. Scrolling scrubs the frames; WebGL draws the live layers on top (spindrift, signal paths, trail data, the display in the lens, the last stop's snow shapes) through the same camera. `?nofilm` shows the all-real-time version.

