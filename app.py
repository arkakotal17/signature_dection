from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import os

app = Flask(__name__)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(
    BASE_DIR,
    "data"
)

REFERENCE_IMAGE = os.path.join(
    DATA_DIR,
    "reference.png"
)

os.makedirs(
    DATA_DIR,
    exist_ok=True
)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 256

# Initial threshold.
# We will tune this after testing real and fake signatures.
MATCH_THRESHOLD = 0.62


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html",
        reference_exists=os.path.exists(REFERENCE_IMAGE),
        result=None,
        error=None,
        success_message=None
    )


# ============================================================
# DECODE IMAGE
# ============================================================

def decode_image(file):

    data = file.read()

    if not data:
        return None

    image = cv2.imdecode(
        np.frombuffer(data, np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    return image


# ============================================================
# PREPROCESS SIGNATURE
# ============================================================

def preprocess_signature(image):

    if image is None:
        return None

    # Resize
    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # Blur
    blurred = cv2.GaussianBlur(
        image,
        (5, 5),
        0
    )

    # Binarization
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Remove small noise
    kernel = np.ones(
        (2, 2),
        np.uint8
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    # Find signature
    points = cv2.findNonZero(binary)

    if points is None:

        return np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8
        )

    # Bounding box
    x, y, w, h = cv2.boundingRect(points)

    # Add margin
    margin = 10

    x1 = max(
        0,
        x - margin
    )

    y1 = max(
        0,
        y - margin
    )

    x2 = min(
        IMAGE_SIZE,
        x + w + margin
    )

    y2 = min(
        IMAGE_SIZE,
        y + h + margin
    )

    cropped = binary[
        y1:y2,
        x1:x2
    ]

    if cropped.size == 0:
        return None

    # Keep aspect ratio
    h, w = cropped.shape

    scale = min(
        220 / max(w, 1),
        180 / max(h, 1)
    )

    new_w = max(
        1,
        int(w * scale)
    )

    new_h = max(
        1,
        int(h * scale)
    )

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # Center signature
    canvas = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.uint8
    )

    start_x = (
        IMAGE_SIZE - new_w
    ) // 2

    start_y = (
        IMAGE_SIZE - new_h
    ) // 2

    canvas[
        start_y:start_y + new_h,
        start_x:start_x + new_w
    ] = resized

    return canvas


# ============================================================
# GRADIENT FEATURES
# ============================================================

def extract_gradient_features(image):

    if image is None:
        return None

    # Normalize
    img = image.astype(
        np.float32
    ) / 255.0

    # Sobel X
    gx = cv2.Sobel(
        img,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    # Sobel Y
    gy = cv2.Sobel(
        img,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    # Gradient magnitude
    magnitude = cv2.magnitude(
        gx,
        gy
    )

    # Resize gradient information
    gx_small = cv2.resize(
        gx,
        (32, 32)
    )

    gy_small = cv2.resize(
        gy,
        (32, 32)
    )

    magnitude_small = cv2.resize(
        magnitude,
        (32, 32)
    )

    # Normalize magnitude
    max_value = np.max(
        magnitude_small
    )

    if max_value > 0:

        magnitude_small = (
            magnitude_small /
            max_value
        )

    # Combine
    features = np.concatenate(
        [
            gx_small.flatten(),
            gy_small.flatten(),
            magnitude_small.flatten()
        ]
    )

    return features.astype(
        np.float32
    )


# ============================================================
# STRUCTURAL FEATURES
# ============================================================

def extract_structural_features(image):

    if image is None:
        return None

    binary = (
        image > 0
    ).astype(
        np.float32
    )

    # Small image
    small = cv2.resize(
        binary,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    # Horizontal projection
    horizontal = np.sum(
        binary,
        axis=1
    )

    horizontal = horizontal / (
        np.max(horizontal) + 1e-8
    )

    # Vertical projection
    vertical = np.sum(
        binary,
        axis=0
    )

    vertical = vertical / (
        np.max(vertical) + 1e-8
    )

    # Combine
    features = np.concatenate(
        [
            small.flatten(),
            horizontal,
            vertical
        ]
    )

    return features.astype(
        np.float32
    )


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(
    feature_a,
    feature_b
):

    if (
        feature_a is None
        or feature_b is None
    ):
        return 0.0

    norm_a = np.linalg.norm(
        feature_a
    )

    norm_b = np.linalg.norm(
        feature_b
    )

    if norm_a == 0 or norm_b == 0:
        return 0.0

    score = np.dot(
        feature_a,
        feature_b
    ) / (
        norm_a * norm_b
    )

    return float(
        np.clip(
            score,
            0.0,
            1.0
        )
    )


# ============================================================
# SHAPE SIMILARITY
# ============================================================

def shape_similarity(
    original,
    candidate
):

    if (
        original is None
        or candidate is None
    ):
        return 0.0

    original_binary = (
        original > 0
    ).astype(
        np.float32
    )

    candidate_binary = (
        candidate > 0
    ).astype(
        np.float32
    )

    intersection = np.sum(
        original_binary *
        candidate_binary
    )

    original_area = np.sum(
        original_binary
    )

    candidate_area = np.sum(
        candidate_binary
    )

    if (
        original_area == 0
        or candidate_area == 0
    ):
        return 0.0

    dice = (
        2.0 * intersection
    ) / (
        original_area
        + candidate_area
        + 1e-8
    )

    return float(
        np.clip(
            dice,
            0.0,
            1.0
        )
    )


# ============================================================
# CONTOUR SHAPE SIMILARITY
# ============================================================

def contour_similarity(
    original,
    candidate
):

    if (
        original is None
        or candidate is None
    ):
        return 0.0

    contours_a, _ = cv2.findContours(
        original,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours_b, _ = cv2.findContours(
        candidate,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if (
        len(contours_a) == 0
        or len(contours_b) == 0
    ):
        return 0.0

    contour_a = max(
        contours_a,
        key=cv2.contourArea
    )

    contour_b = max(
        contours_b,
        key=cv2.contourArea
    )

    area_a = cv2.contourArea(
        contour_a
    )

    area_b = cv2.contourArea(
        contour_b
    )

    if area_a <= 0 or area_b <= 0:
        return 0.0

    # Hu moments
    hu_a = cv2.HuMoments(
        cv2.moments(contour_a)
    ).flatten()

    hu_b = cv2.HuMoments(
        cv2.moments(contour_b)
    ).flatten()

    # Log transform
    hu_a = -np.sign(hu_a) * np.log10(
        np.abs(hu_a) + 1e-12
    )

    hu_b = -np.sign(hu_b) * np.log10(
        np.abs(hu_b) + 1e-12
    )

    difference = np.mean(
        np.abs(
            hu_a - hu_b
        )
    )

    # Convert difference to similarity
    score = 1.0 / (
        1.0 + difference
    )

    # Area similarity
    area_ratio = min(
        area_a,
        area_b
    ) / max(
        area_a,
        area_b
    )

    final_score = (
        0.70 * score
        +
        0.30 * area_ratio
    )

    return float(
        np.clip(
            final_score,
            0.0,
            1.0
        )
    )


# ============================================================
# COMPLETE VERIFICATION
# ============================================================

def verify_signatures(
    original,
    candidate
):

    # --------------------------------------------------------
    # Original was already processed when registered.
    # --------------------------------------------------------

    original_processed = cv2.resize(
        original,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------------------------
    # Process candidate
    # --------------------------------------------------------

    candidate_processed = preprocess_signature(
        candidate
    )

    if candidate_processed is None:

        return (
            False,
            0.0,
            0.0,
            0.0,
            0.0
        )

    # --------------------------------------------------------
    # Gradient features
    # --------------------------------------------------------

    original_gradient = (
        extract_gradient_features(
            original_processed
        )
    )

    candidate_gradient = (
        extract_gradient_features(
            candidate_processed
        )
    )

    gradient_score = cosine_similarity(
        original_gradient,
        candidate_gradient
    )

    # --------------------------------------------------------
    # Structural features
    # --------------------------------------------------------

    original_structure = (
        extract_structural_features(
            original_processed
        )
    )

    candidate_structure = (
        extract_structural_features(
            candidate_processed
        )
    )

    structure_score = cosine_similarity(
        original_structure,
        candidate_structure
    )

    # --------------------------------------------------------
    # Binary shape
    # --------------------------------------------------------

    shape_score = shape_similarity(
        original_processed,
        candidate_processed
    )

    # --------------------------------------------------------
    # Contour shape
    # --------------------------------------------------------

    contour_score = contour_similarity(
        original_processed,
        candidate_processed
    )

    # --------------------------------------------------------
    # FINAL SCORE
    #
    # Gradient  = 30%
    # Structure = 20%
    # Shape     = 25%
    # Contour   = 25%
    # --------------------------------------------------------

    final_score = (
        0.30 * gradient_score
        +
        0.20 * structure_score
        +
        0.25 * shape_score
        +
        0.25 * contour_score
    )

    final_score = float(
        np.clip(
            final_score,
            0.0,
            1.0
        )
    )

    # --------------------------------------------------------
    # Decision
    # --------------------------------------------------------

    genuine = (
        final_score >= MATCH_THRESHOLD
    )

    return (
        genuine,
        gradient_score,
        structure_score,
        shape_score,
        contour_score,
        final_score
    )


# ============================================================
# REGISTER ORIGINAL - HTML
# ============================================================

@app.route(
    "/register-reference",
    methods=["POST"]
)
def register_reference():

    file = request.files.get(
        "reference_signature"
    )

    if (
        file is None
        or file.filename == ""
    ):

        return render_template(
            "index.html",
            reference_exists=False,
            result=None,
            error=
                "Please select the original signature.",
            success_message=None
        )

    image = decode_image(
        file
    )

    if image is None:

        return render_template(
            "index.html",
            reference_exists=False,
            result=None,
            error=
                "Could not read the signature image.",
            success_message=None
        )

    processed = preprocess_signature(
        image
    )

    if processed is None:

        return render_template(
            "index.html",
            reference_exists=False,
            result=None,
            error=
                "Could not process the signature.",
            success_message=None
        )

    if not cv2.imwrite(
        REFERENCE_IMAGE,
        processed
    ):

        return render_template(
            "index.html",
            reference_exists=False,
            result=None,
            error=
                "Could not save the original signature.",
            success_message=None
        )

    return render_template(
        "index.html",
        reference_exists=True,
        result=None,
        error=None,
        success_message=
            "Original signature registered successfully."
    )


# ============================================================
# VERIFY - HTML
# ============================================================

@app.route(
    "/verify",
    methods=["POST"]
)
def verify_signature_route():

    if not os.path.exists(
        REFERENCE_IMAGE
    ):

        return render_template(
            "index.html",
            reference_exists=False,
            result=None,
            error=
                "Please register the original signature first.",
            success_message=None
        )

    file = request.files.get(
        "test_signature"
    )

    if (
        file is None
        or file.filename == ""
    ):

        return render_template(
            "index.html",
            reference_exists=True,
            result=None,
            error=
                "Please scan or upload a signature.",
            success_message=None
        )

    candidate = decode_image(
        file
    )

    if candidate is None:

        return render_template(
            "index.html",
            reference_exists=True,
            result=None,
            error=
                "Could not read the scanned signature.",
            success_message=None
        )

    original = cv2.imread(
        REFERENCE_IMAGE,
        cv2.IMREAD_GRAYSCALE
    )

    if original is None:

        return render_template(
            "index.html",
            reference_exists=False,
            result=None,
            error=
                "Original signature could not be loaded.",
            success_message=None
        )

    try:

        result_data = verify_signatures(
            original,
            candidate
        )

        genuine = result_data[0]

        gradient_score = result_data[1]
        structure_score = result_data[2]
        shape_score = result_data[3]
        contour_score = result_data[4]
        final_score = result_data[5]

    except Exception as e:

        return render_template(
            "index.html",
            reference_exists=True,
            result=None,
            error=
                "Verification error: " + str(e),
            success_message=None
        )

    if genuine:

        result = {
            "class_name": "genuine",
            "status": "GENUINE",
            "message":
                "The signature matches the original signature."
        }

    else:

        result = {
            "class_name": "fake",
            "status": "FAKE",
            "message":
                "The signature does not match the original signature."
        }

    print()
    print("=" * 60)
    print("SIGNATURE VERIFICATION RESULT")
    print("=" * 60)
    print(
        "Gradient Score :",
        round(gradient_score, 4)
    )
    print(
        "Structure Score:",
        round(structure_score, 4)
    )
    print(
        "Shape Score    :",
        round(shape_score, 4)
    )
    print(
        "Contour Score  :",
        round(contour_score, 4)
    )
    print(
        "Final Score    :",
        round(final_score, 4)
    )
    print(
        "Threshold      :",
        MATCH_THRESHOLD
    )
    print(
        "Result         :",
        result["status"]
    )
    print("=" * 60)
    print()

    return render_template(
        "index.html",
        reference_exists=True,
        result=result,
        error=None,
        success_message=None
    )


# ============================================================
# API REGISTER ORIGINAL
# ============================================================

@app.route(
    "/api/reference",
    methods=["POST"]
)
def api_reference():

    try:

        file = request.files.get(
            "reference"
        )

        if (
            file is None
            or file.filename == ""
        ):

            return jsonify({
                "success": False,
                "error":
                    "Please select the original signature."
            }), 400

        image = decode_image(
            file
        )

        if image is None:

            return jsonify({
                "success": False,
                "error":
                    "Could not read the signature."
            }), 400

        processed = preprocess_signature(
            image
        )

        if processed is None:

            return jsonify({
                "success": False,
                "error":
                    "Could not process the signature."
            }), 400

        success = cv2.imwrite(
            REFERENCE_IMAGE,
            processed
        )

        if not success:

            return jsonify({
                "success": False,
                "error":
                    "Could not save the original signature."
            }), 500

        print()
        print("=" * 60)
        print("ORIGINAL SIGNATURE REGISTERED")
        print("=" * 60)
        print()

        return jsonify({
            "success": True,
            "message":
                "Original signature registered successfully."
        })

    except Exception as e:

        print(
            "REFERENCE ERROR:",
            str(e)
        )

        return jsonify({
            "success": False,
            "error":
                "Registration error: " + str(e)
        }), 500


# ============================================================
# API VERIFY
# ============================================================

@app.route(
    "/api/verify",
    methods=["POST"]
)
def api_verify():

    try:

        # ----------------------------------------------------
        # Reference check
        # ----------------------------------------------------

        if not os.path.exists(
            REFERENCE_IMAGE
        ):

            return jsonify({
                "success": False,
                "error":
                    "Please register the original signature first."
            }), 400

        # ----------------------------------------------------
        # Get test signature
        # ----------------------------------------------------

        file = request.files.get(
            "signature"
        )

        if (
            file is None
            or file.filename == ""
        ):

            return jsonify({
                "success": False,
                "error":
                    "Please scan or upload a signature."
            }), 400

        # ----------------------------------------------------
        # Decode test image
        # ----------------------------------------------------

        candidate = decode_image(
            file
        )

        if candidate is None:

            return jsonify({
                "success": False,
                "error":
                    "Could not read the scanned signature."
            }), 400

        # ----------------------------------------------------
        # Load processed original
        # ----------------------------------------------------

        original = cv2.imread(
            REFERENCE_IMAGE,
            cv2.IMREAD_GRAYSCALE
        )

        if original is None:

            return jsonify({
                "success": False,
                "error":
                    "Original signature could not be loaded."
            }), 500

        # ----------------------------------------------------
        # VERIFY
        # ----------------------------------------------------

        result_data = verify_signatures(
            original,
            candidate
        )

        genuine = result_data[0]

        gradient_score = result_data[1]
        structure_score = result_data[2]
        shape_score = result_data[3]
        contour_score = result_data[4]
        final_score = result_data[5]

        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        if genuine:

            verdict = "GENUINE"

            message = (
                "The signature matches "
                "the original signature."
            )

        else:

            verdict = "FAKE"

            message = (
                "The signature does not match "
                "the original signature."
            )

        # ----------------------------------------------------
        # TERMINAL
        # ----------------------------------------------------

        print()
        print("=" * 60)
        print("SIGNATURE VERIFICATION")
        print("=" * 60)

        print(
            "Gradient Score :",
            round(gradient_score, 4)
        )

        print(
            "Structure Score:",
            round(structure_score, 4)
        )

        print(
            "Shape Score    :",
            round(shape_score, 4)
        )

        print(
            "Contour Score  :",
            round(contour_score, 4)
        )

        print(
            "Final Score    :",
            round(final_score, 4)
        )

        print(
            "Threshold      :",
            MATCH_THRESHOLD
        )

        print(
            "Result         :",
            verdict
        )

        print("=" * 60)
        print()

        # ----------------------------------------------------
        # JSON
        # ----------------------------------------------------

        return jsonify({
            "success": True,
            "verdict": verdict,
            "message": message
        })

    except Exception as e:

        print()
        print("=" * 60)
        print("VERIFICATION ERROR")
        print("=" * 60)
        print(
            "Error:",
            str(e)
        )
        print("=" * 60)
        print()

        return jsonify({
            "success": False,
            "error":
                "Verification error: " + str(e)
        }), 500


# ============================================================
# REFERENCE STATUS
# ============================================================

@app.route(
    "/api/reference",
    methods=["GET"]
)
def reference_status():

    return jsonify({
        "success": True,
        "reference_available":
            os.path.exists(
                REFERENCE_IMAGE
            )
    })


# ============================================================
# RESET REFERENCE
# ============================================================

@app.route(
    "/api/reference/reset",
    methods=["POST"]
)
def reset_reference():

    try:

        if os.path.exists(
            REFERENCE_IMAGE
        ):

            os.remove(
                REFERENCE_IMAGE
            )

        return jsonify({
            "success": True,
            "message":
                "Original signature removed."
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 60)
    print("                 SIGNNOVA")
    print("       SIGNATURE VERIFICATION SYSTEM")
    print("=" * 60)
    print(
        "Server: http://127.0.0.1:5000"
    )
    print("=" * 60)
    print()

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )