# Image Similarity Detection

Image Processing course project (2026) by **Ahmet Mert Mete** (220218023) and **Adnan Efe Koç** (220218037)

Gives two images a similarity score from 0 to 100 that stays high when one is a rotated, resized, cropped or edited copy of the other, and shows why.

![Interface](image-similarity-detection/docs/app.png)

| | |
|---|---|
| **Report** | [PDF](image-similarity-detection/docs/report.pdf) · [Word](image-similarity-detection/docs/report.docx) |
| **Presentation (5 slides)** | [PDF](image-similarity-detection/docs/presentation.pdf) · [PowerPoint](image-similarity-detection/docs/presentation.pptx) |
| **Code and full documentation** | [image-similarity-detection/](image-similarity-detection/) |

## Run it

```bash
git clone https://github.com/Ahmerte/Image_Similarity_Detection_Project.git
cd Image_Similarity_Detection_Project/image-similarity-detection
pip install -r requirements.txt
streamlit run app.py
```

**Result:** on 504 test pairs it found 369 of 378 altered copies and raised no false alarm on 126 unrelated pairs.
