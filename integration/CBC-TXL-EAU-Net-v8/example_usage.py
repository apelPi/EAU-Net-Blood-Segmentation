"""Count blood cells in one smear image with EAU-Net v8 + learned centres.

    python example_usage.py path/to/smear.jpg
"""
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('eaunet_v8_inference', HERE / 'eaunet_v8_inference.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

predictor = mod.BloodCellInference(str(HERE / 'EAUNet_v8_centres.pth'))
bgr = cv2.imread(sys.argv[1])
result = predictor.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
print('counts:', result['counts'])

# Overlay: class mask (RBC red, WBC green, platelet blue) and one dot per counted cell
overlay = bgr.copy()
colours = {1: (0, 0, 255), 2: (0, 255, 0), 3: (255, 0, 0)}
for cid, c in colours.items():
    m = result['mask'] == cid
    overlay[m] = (0.6 * overlay[m] + 0.4 * np.array(c)).astype('uint8')
for name, pts in result['centres'].items():
    for x, y in pts:
        cv2.circle(overlay, (int(x), int(y)), 4, (255, 255, 255), -1)
out = Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem + '_eaunet_v8.jpg')
cv2.imwrite(str(out), overlay)
print('overlay ->', out)
