# TreeChoir

Ying Lin · Digital Skills coding module · DfPI · The Bartlett, UCL · November–December 2026

TreeChoir is a project about pareidolia, seeing faces in things that have none, studied through photographs of trees.
It asks: when does a person see a face in a tree, and does a face detector see the same one?
Trees with a face sing in a choir (soprano, alto, tenor, bass). The others play in an orchestra, and the part of the tree in the photo
(bark, leaves, roots, ...) decides the instrument. Visitors meet a tree pal, conduct the choir with their face and hands through the
camera, and mark the faces they see.

## What is in this repository

| Path | What it is |
|---|---|
| `fetch_inat.py` | Web scraping of 2,000 tree photos from the iNaturalist API (40 species × 50, open licences only) |
| `fetch_faces.py` | Face-like trees from Wikimedia Commons and iNaturalist projects |
| `fetch_sounds.py` | 193 sounds per tree part from Freesound and Wikimedia Commons (needs your own Freesound key: `--key` or `freesound_key.txt`) |
| `analyze_faces.py` | Haar cascade (OpenCV) and CLIP face scores for every image → `analysis/analysis.csv` |
| `app.py` | Flask site: trees, search, votes, face marks, tree-pal match, Ollama stories, Blender MCP |
| `web/index.html` | The whole front end (HTML, CSS, JS; MediaPipe for the conductor, Web Audio for the choir) |
| `pareidolia/` | Fine-tuning RetinaFace on MIT's Faces in Things, scoring all trees, comparison and Blender scene scripts |
| `analysis/` | Results: `analysis.csv`, `detector_scores.csv`, `pareidolia_compare.csv`, `pareidolia/results.json`, votes and face marks |
| `data/*_meta.csv` | One row per photo or sound: source, author, licence, URL |
| `*.bat` | Numbered Windows launchers, in the order they were run |

## What is not in this repository, and where it is

- **Photos and sounds** (`data/trees/`, `data/faces_curated/`, `data/sounds/`, about 760 MB): on OneDrive: https://liveuclac-my.sharepoint.com/:f:/g/personal/ucbv678_ucl_ac_uk/IgCoOohP8YDVTajFWHlPULHeAXxjeEC7wdRjHRN3ymcl8XY?e=R7Y8Nu. Licences are listed per file in the `data/*_meta.csv` files.
- **The 50 manually collected trees** and every image made from them: not published, because they were saved from Google Images and their licences are unknown. Their scores and face boxes are in `analysis/`.
- **Faces in Things** (Hamilton et al., ECCV 2024): https://github.com/mhamilton723/FacesInThings
- **RetinaFace code**: https://github.com/biubug6/Pytorch_Retinaface (put in `ext/`). Pretrained weights from the elliottzheng/face-detection release. The fine-tuned weights (300 MB) are not included.
- **The title lettering** (`web/title_twigs.png`) is left out until the source of the alphabet image is checked, so the title shows as text.

## How to run (Windows)

```
py -m pip install -r requirements.txt
4_run_interface.bat
```

The site opens at http://127.0.0.1:5050. The camera works only on 127.0.0.1 or localhost. To see the trees, put the photo folders from OneDrive into `data/`.
Stories need Ollama running locally (`llama3.2` or any installed model). The Blender scene needs Blender with the MCP add-on on port 9876.

## Main results (50 trees with faces, 1,727 ordinary iNaturalist trees, threshold 0.5)

| Model | Faces found (of 50) | Box on the marked face | Ordinary trees flagged |
|---|---|---|---|
| Haar cascade, strict | 11 | 5 | 3 (0.2%) |
| Haar cascade, permissive | 47 | – | 1,409 (82%) |
| CLIP ViT-B/32 | 45 | no box | 17 (1%) |
| RetinaFace, pretrained on human faces | 4 | 6 | 76 (4%) |
| RetinaFace, fine-tuned on Faces in Things (20 rounds, 3,217 images) | 50 | 34 (IoU ≥ 0.5); 45 counting box centres inside the mark | 690 (40%) |

## Privacy

Camera frames are processed in the browser and on the local server and never saved. Votes store only yes or no.
