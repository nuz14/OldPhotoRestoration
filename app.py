
from flask import Flask, request, render_template_string
import cv2
import numpy as np
import base64

app = Flask(__name__)

PAGE = """
<!DOCTYPE html>
<html>
<head>
<title>Old Photo Restoration</title>
<style>
body {
    font-family: Arial;
    background: #f3f0ff;
    text-align: center;
    padding: 30px;
}
.container {
    background: white;
    padding: 25px;
    border-radius: 15px;
    max-width: 800px;
    margin: auto;
}
.images {
    display: flex;
    justify-content: center;
    gap: 20px;
    flex-wrap: wrap;
}
.images img {
    width: 300px;
    max-width: 100%;
    border-radius: 10px;
}
button {
    background: #7655c9;
    color: white;
    padding: 12px 20px;
    border: 0;
    border-radius: 8px;
    cursor: pointer;
}
</style>
</head>
<body>
<div class="container">
<h1>📷 Old Photo Restoration</h1>
<p>Restore old photos by reducing noise and improving contrast.</p>

<form method="POST" enctype="multipart/form-data">
<input type="file" name="photo" accept="image/*" required>
<br><br>
<button type="submit">Restore Photo</button>
</form>

{% if original %}
<div class="images">
<div>
<h3>Original Photo</h3>
<img src="{{ original }}">
</div>
<div>
<h3>Restored Photo</h3>
<img src="{{ restored }}">
</div>
</div>
<br>
<a href="{{ restored }}" download="restored_photo.jpg">
Download Restored Photo
</a>
{% endif %}

{% if error %}
<p>{{ error }}</p>
{% endif %}
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    original = restored = error = None

    if request.method == "POST":
        file = request.files.get("photo")

        if not file or not file.filename:
            error = "Please select a photo."

        elif not file.filename.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp")
        ):
            error = "Please upload JPG, PNG, or BMP."

        else:
            data = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)

            if img is None:
                error = "Could not read this image."

            else:
                clean = cv2.fastNlMeansDenoisingColored(
                    img, None, 10, 10, 7, 21
                )

                lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)

                l = cv2.createCLAHE(
                    clipLimit=2.0,
                    tileGridSize=(8, 8)
                ).apply(l)

                clean = cv2.cvtColor(
                    cv2.merge((l, a, b)),
                    cv2.COLOR_LAB2BGR
                )

                _, original_data = cv2.imencode(".jpg", img)
                _, restored_data = cv2.imencode(".jpg", clean)

                original = "data:image/jpeg;base64," + base64.b64encode(
                    original_data
                ).decode("utf-8")

                restored = "data:image/jpeg;base64," + base64.b64encode(
                    restored_data
                ).decode("utf-8")

    return render_template_string(
        PAGE,
        original=original,
        restored=restored,
        error=error
    )


if __name__ == "__main__":
    app.run()
