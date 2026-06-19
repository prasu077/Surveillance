import streamlit as st
import pandas as pd
import os
from pathlib import Path
from PIL import Image
from datetime import datetime

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="AI Surveillance Dashboard",
    page_icon="🚨",
    layout="wide"
)

# ==========================
# PATHS
# ==========================

LOG_FILE = "logs/incident_log.txt"
INCIDENT_FOLDER = "incidents"

# ==========================
# HEADER
# ==========================

st.title("🚨 AI Video Surveillance Assistant")

st.markdown("""
Real-Time Anomaly Monitoring Dashboard

Supported Events:

- Loitering Detection
- Crowd Formation Detection
- Fall Detection
- Abandoned Object Detection
""")

st.divider()

# ==========================
# INCIDENT STATISTICS
# ==========================

incident_files = []

if os.path.exists(INCIDENT_FOLDER):
    incident_files = [
        f for f in os.listdir(INCIDENT_FOLDER)
        if f.endswith(".jpg")
    ]

total_incidents = len(incident_files)

fall_count = len(
    [f for f in incident_files if "fall" in f.lower()]
)

crowd_count = len(
    [f for f in incident_files if "crowd" in f.lower()]
)

loiter_count = len(
    [f for f in incident_files if "loiter" in f.lower()]
)

abandoned_count = len(
    [f for f in incident_files if "abandoned" in f.lower()]
)

# ==========================
# METRICS
# ==========================

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Total Incidents",
    total_incidents
)

col2.metric(
    "Loitering",
    loiter_count
)

col3.metric(
    "Crowd Events",
    crowd_count
)

col4.metric(
    "Falls",
    fall_count
)

col5.metric(
    "Abandoned Objects",
    abandoned_count
)

st.divider()

# ==========================
# INCIDENT LOGS
# ==========================

st.subheader("📋 Incident Logs")

if os.path.exists(LOG_FILE):

    with open(
        LOG_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        logs = file.read()

    st.text_area(
        "System Logs",
        logs,
        height=300
    )

else:
    st.info("No logs available.")

st.divider()

# ==========================
# INCIDENT GALLERY
# ==========================

st.subheader("📸 Incident Gallery")

if len(incident_files) == 0:

    st.warning(
        "No incident images found."
    )

else:

    incident_files.sort(reverse=True)

    cols = st.columns(3)

    for index, image_name in enumerate(
        incident_files
    ):

        image_path = os.path.join(
            INCIDENT_FOLDER,
            image_name
        )

        with cols[index % 3]:

            st.image(
                image_path,
                use_container_width=True
            )

            st.caption(image_name)

st.divider()

# ==========================
# INCIDENT TABLE
# ==========================

st.subheader("📊 Incident Summary")

data = []

for file in incident_files:

    event_type = "Unknown"

    lower = file.lower()

    if "fall" in lower:
        event_type = "Fall"

    elif "crowd" in lower:
        event_type = "Crowd"

    elif "loiter" in lower:
        event_type = "Loitering"

    elif "abandoned" in lower:
        event_type = "Abandoned Object"

    path = os.path.join(
        INCIDENT_FOLDER,
        file
    )

    timestamp = datetime.fromtimestamp(
        os.path.getmtime(path)
    )

    data.append(
        {
            "Event": event_type,
            "Time": timestamp
        }
    )

if data:

    df = pd.DataFrame(data)

    st.dataframe(
        df,
        use_container_width=True
    )

else:

    st.info(
        "No incidents recorded."
    )

st.divider()

# ==========================
# FOOTER
# ==========================

st.success(
    "System Ready ✅"
)