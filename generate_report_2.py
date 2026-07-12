
import json
import base64
import requests
from pathlib import Path
import os
from dotenv import load_dotenv

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    PageBreak,
    Table,
    TableStyle
)

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm

from requests.exceptions import ReadTimeout


ROOT_DIR = Path(
    "/Users/ananya/Documents/Coding/criss/project"
)

MAP_IMAGE = "map.png"
ROBOT_PATH_IMAGE = "robot_path.png"

load_dotenv(ROOT_DIR / ".env")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning-20260428:free"
#MODEL = "nvidia/nemotron-nano-12b-v2-vl:free"


URL = "https://openrouter.ai/api/v1/chat/completions"

HEADERS = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json"
}


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def call_openrouter(messages):

    payload = {
        "model": MODEL,
        "messages": messages
    }

    for attempt in range(3):

        try:

            response = requests.post(
                URL,
                headers=HEADERS,
                json=payload,
                timeout=(10,60)
            )

            response.raise_for_status()

            return response.json()["choices"][0]["message"]["content"]

        except ReadTimeout:

            print(f"Timeout... retry {attempt+1}/3")

    raise RuntimeError("Model repeatedly timed out.")


DESCRIPTION_PROMPT = """
You are a vision-based object classifier for an autonomous Mars rover.

You will receive one image.

Determine whether the image contains a meaningful artificial object that should be included in the mission report.

DO NOT report:

- terrain
- rocks
- sand
- sky
- walls
- scenery
- rover hardware
- rover chassis
- rover wheels
- robot arm
- fiducial markers
- AprilTags
- ArUco markers
- QR markers
- signs
- signposts
- calibration targets
- blurry or ambiguous objects

Return ONLY valid JSON.

If the object should NOT be reported:

{
    "report": false
}

If it SHOULD be reported:

{
    "report": true,
    "name": "<object name>",
    "description": "<one sentence>"
}

Do not include markdown.
"""

BLACKLIST = [
    "unknown",
    "unknown object",
    "rover",
    "rover structure",
    "rover chassis",
    "rover hardware",
    "robot",
    "robot arm",
    "wheel",
    "marker",
    "fiducial",
    "aruco",
    "apriltag",
    "qr",
    "sign",
    "signpost",
    "calibration",
]

BORDERLINE = [
    "panel",
    "box",
    "frame",
    "structure",
    "equipment",
    "device",
    "container"
]

def is_blacklisted(name):

    name = name.lower()

    return any(word in name for word in BLACKLIST)


def is_borderline(name):

    name = name.lower()

    return any(word in name for word in BORDERLINE)

def verify_detection(name, description):

    prompt = f"""
A vision model detected:

Object:
{name}

Description:
{description}

Reject if the object is:

- rover hardware
- rover chassis
- robot part
- fiducial marker
- AprilTag
- ArUco marker
- QR marker
- sign
- signpost
- terrain
- rock
- scenery

Return ONLY:

YES

or

NO
"""

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    try:

        answer = call_openrouter(messages)

        return answer.strip().upper() == "YES"

    except:

        return False


def generate_description(image_path):

    base64_image = encode_image(image_path)

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": DESCRIPTION_PROMPT
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url":
                        f"data:image/jpeg;base64,{base64_image}"
                    }
                }
            ]
        }
    ]

    try:
        result = call_openrouter(messages)
        print("=" * 80)
        print(result)
        print("=" * 80)

        result = json.loads(result)

        if not result.get("report", False):
            return None

        return result

    except Exception as e:
        print("Description generation failed:", e)
        return None


def generate_mars_relevance(name, description):

    prompt = f"""
You are preparing a mission report for a Mars rover.

Object:
{name}

Description:
{description}

Write 2-3 concise sentences explaining:

1. Why this object is unusual in a Mars-like environment.
2. What it may indicate about the environment.
3. Why mission operators should be aware of it.

Return plain text only.
"""

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    try:
        return call_openrouter(messages).strip()

    except Exception as e:
        print("Mars relevance generation failed:", e)
        return ""


landmarks = []

for landmark_dir in sorted(ROOT_DIR.glob("landmark_*")):

    data_file = landmark_dir / "data.json"

    if not data_file.exists():
        continue

    image_file = landmark_dir / "screenshot.jpg"

    if not image_file.exists():
        image_file = landmark_dir / "snapshot.jpg"

    if not image_file.exists():
        continue

    with open(data_file) as f:
        data = json.load(f)


    if not data.get("vlm_description"):

        print(f"Generating description for {landmark_dir.name}")

        try:
            result = generate_description(image_file)
        except Exception as e:
            print(f"Skipping {landmark_dir.name}: {e}")
            continue

        if result is None:
            print("Rejected by model.")
            continue

        name = result["name"]

        if is_blacklisted(name):
            print("Rejected by blacklist:", name)
            continue

        if is_borderline(name):

            if not verify_detection(
                result["name"],
                result["description"]
            ):
                print("Rejected by verifier:", name)
                continue

        data["object_name"] = result["name"]
        data["vlm_description"] = result["description"]


    if not data.get("vlm_mars_relation"):

        print(f"Generating mission relevance for {landmark_dir.name}")

        data["vlm_mars_relation"] = generate_mars_relevance(
            data["object_name"],
            data["vlm_description"]
        )

    with open(data_file, "w") as f:
        json.dump(data, f, indent=2)

    data["image_path"] = str(image_file)

    landmarks.append(data)


styles = getSampleStyleSheet()

doc = SimpleDocTemplate(
    "mars_rover_report.pdf"
)

story = []


story.append(Spacer(1, 6 * cm))

story.append(
    Paragraph(
        "Mars Rover Landmark Report",
        styles["Title"]
    )
)

story.append(Spacer(1, 1 * cm))

story.append(
    Paragraph(
        "Autonomous Marsyard Exploration Mission",
        styles["Heading2"]
    )
)

story.append(PageBreak())


story.append(
    Paragraph(
        "General Findings",
        styles["Title"]
    )
)

story.append(
    Paragraph(
        f"""
        The rover completed autonomous exploration
        and reported {len(landmarks)} landmarks.
        """,
        styles["BodyText"]
    )
)

story.append(Spacer(1, 0.3 * cm))

if Path(MAP_IMAGE).exists():

    story.append(
        Image(
            MAP_IMAGE,
            width=14 * cm,
            height=10 * cm
        )
    )

    story.append(Spacer(1, 0.3 * cm))

if Path(ROBOT_PATH_IMAGE).exists():

    story.append(
        Image(
            ROBOT_PATH_IMAGE,
            width=14 * cm,
            height=6 * cm
        )
    )

story.append(Spacer(1, 0.5 * cm))

table_data = [
    ["Landmark", "Object", "X", "Y"]
]

for lm in landmarks:

    pos = lm["position"]

    table_data.append([
        lm["id"],
        lm.get("object_name", "Unknown"),
        f"{pos['x']:.2f}",
        f"{pos['y']:.2f}"
    ])

table = Table(table_data)

table.setStyle(
    TableStyle([
        ("GRID", (0, 0), (-1, -1), 1, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
    ])
)

story.append(table)

story.append(PageBreak())


for lm in landmarks:

    story.append(
        Paragraph(
            lm.get("object_name", "Unknown Object"),
            styles["Title"]
        )
    )

    story.append(Spacer(1, 0.3 * cm))

    story.append(
        Image(
            lm["image_path"],
            width=10 * cm,
            height=7 * cm
        )
    )

    story.append(Spacer(1, 0.3 * cm))

    story.append(
        Paragraph(
            "Description",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            lm.get("vlm_description", ""),
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 0.2 * cm))

    story.append(
        Paragraph(
            "Mission Relevance",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            lm.get("vlm_mars_relation", ""),
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 0.2 * cm))

    pos = lm["position"]

    story.append(
        Paragraph(
            f"""
            <b>Coordinates</b><br/>
            X: {pos['x']:.2f}<br/>
            Y: {pos['y']:.2f}<br/>
            Z: {pos['z']:.2f}
            """,
            styles["BodyText"]
        )
    )

    story.append(PageBreak())


doc.build(story)

print("Report generated: mars_rover_report.pdf")

