from datetime import datetime

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUTPUT_FILE = "AKTU_PROJECT_REPORT.pdf"


def add_cover_page(pdf):
    fig = plt.figure(figsize=(8.27, 11.69), dpi=240)
    ax = fig.add_subplot(111)
    ax.axis("off")

    ax.text(0.5, 0.95, "DR. A.P.J. ABDUL KALAM TECHNICAL UNIVERSITY, LUCKNOW", ha="center", va="top", fontsize=12, fontweight="bold")
    ax.text(0.5, 0.90, "(AKTU STYLE PROJECT REPORT FORMAT)", ha="center", va="top", fontsize=10)
    ax.text(0.5, 0.83, "MAJOR PROJECT REPORT", ha="center", fontsize=16, fontweight="bold")
    ax.text(0.5, 0.78, "on", ha="center", fontsize=11)
    ax.text(0.5, 0.73, "LIVESTOCK VISION STUDIO", ha="center", fontsize=18, fontweight="bold")
    ax.text(0.5, 0.69, "Deep Learning Based Cattle and Buffalo Breed Recognition", ha="center", fontsize=11)

    ax.text(0.5, 0.60, "Submitted in partial fulfillment of the requirements", ha="center", fontsize=10)
    ax.text(0.5, 0.57, "for the award of degree", ha="center", fontsize=10)
    ax.text(0.5, 0.54, "[B.Tech / MCA / BCA - Edit as needed]", ha="center", fontsize=11, fontweight="bold")

    ax.text(0.15, 0.44, "Submitted By:", fontsize=11, fontweight="bold")
    ax.text(0.15, 0.40, "Name: ____________________________", fontsize=10)
    ax.text(0.15, 0.37, "Roll No: __________________________", fontsize=10)
    ax.text(0.15, 0.34, "Branch: ___________________________", fontsize=10)

    ax.text(0.15, 0.27, "Under the Guidance of:", fontsize=11, fontweight="bold")
    ax.text(0.15, 0.23, "Guide Name: _______________________", fontsize=10)
    ax.text(0.15, 0.20, "Designation: ______________________", fontsize=10)

    ax.text(0.5, 0.11, "Department of ____________________", ha="center", fontsize=10)
    ax.text(0.5, 0.08, "Institute Name ____________________", ha="center", fontsize=10)
    ax.text(0.5, 0.05, f"Session: 20__ - 20__    Generated: {datetime.now().strftime('%d-%m-%Y')}", ha="center", fontsize=9)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_certificate_page(pdf):
    fig = plt.figure(figsize=(8.27, 11.69), dpi=240)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.95, "CERTIFICATE", ha="center", fontsize=16, fontweight="bold")
    body = (
        "This is to certify that the project report entitled\n"
        "\"Livestock Vision Studio: Deep Learning Based Cattle and Buffalo Breed Recognition\"\n"
        "submitted by __________________________ (Roll No. ____________)\n"
        "is a bonafide work carried out under my supervision\n"
        "for partial fulfillment of degree requirements.\n\n"
        "To the best of my knowledge, this work has not been submitted\n"
        "for any other degree/diploma in this or any other university."
    )
    ax.text(0.5, 0.72, body, ha="center", va="center", fontsize=11, linespacing=1.6)
    ax.text(0.12, 0.18, "Project Guide Signature\n\n_____________________", fontsize=10)
    ax.text(0.62, 0.18, "Head of Department\n\n_____________________", fontsize=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_abstract_page(pdf):
    fig = plt.figure(figsize=(8.27, 11.69), dpi=240)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.95, "ABSTRACT", ha="center", fontsize=15, fontweight="bold")
    abstract = (
        "This project presents an end-to-end deep learning based system for cattle and buffalo breed recognition "
        "from images. The proposed system uses a two-stage inference pipeline. In stage one, a gatekeeper model "
        "filters invalid or non-livestock images. In stage two, a breed classifier predicts probable breeds. "
        "To improve confidence reliability, temperature-calibrated softmax and Adaptive Reliability Re-ranking (ARR) "
        "are fused using weighted scoring. The system is deployed through a Flask backend and Streamlit user interface.\n\n"
        "The interface provides image upload, top-k predictions, confidence analytics, and downloadable PDF reports. "
        "The solution is useful for academic demonstration and has practical scope in livestock management and dairy domains."
    )
    ax.text(0.08, 0.84, abstract, fontsize=11, va="top", wrap=True, linespacing=1.5)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_architecture_diagram(pdf):
    fig = plt.figure(figsize=(11.69, 8.27), dpi=240)
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("System Architecture Diagram", fontsize=16, fontweight="bold", pad=18)

    boxes = [
        (0.6, 5.9, 2.0, 1.0, "User Upload\n(Streamlit)"),
        (3.1, 5.9, 2.0, 1.0, "Flask API\n/predict"),
        (5.6, 5.9, 2.2, 1.0, "Gatekeeper\nEfficientNet-B0"),
        (5.6, 3.9, 2.2, 1.0, "Breed Classifier\nEfficientNet-B3"),
        (8.2, 5.9, 1.4, 1.0, "Invalid\nReject"),
        (8.2, 3.9, 1.4, 1.0, "Fusion\nOutput"),
        (3.1, 2.0, 2.4, 1.0, "ARR + Temperature\nCalibration"),
        (0.6, 2.0, 2.0, 1.0, "UI Analytics\n+ PDF Report"),
    ]

    for x, y, w, h, txt in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", linewidth=1.2, edgecolor="#1f4e79", facecolor="#eaf3ff")
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=10)

    arrows = [
        ((2.6, 6.4), (3.1, 6.4)),
        ((5.1, 6.4), (5.6, 6.4)),
        ((7.8, 6.4), (8.2, 6.4)),
        ((6.7, 5.9), (6.7, 4.9)),
        ((7.8, 4.4), (8.2, 4.4)),
        ((5.6, 4.4), (5.5, 2.5)),
        ((3.1, 2.5), (2.6, 2.5)),
    ]
    for (x1, y1), (x2, y2) in arrows:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=14, linewidth=1.4, color="#0f4c81"))

    ax.text(6.2, 5.2, "if invalid", fontsize=9, color="#555")
    ax.text(6.9, 4.6, "if valid", fontsize=9, color="#555")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_flowchart_diagram(pdf):
    fig = plt.figure(figsize=(8.27, 11.69), dpi=240)
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis("off")
    ax.set_title("Inference Workflow Diagram", fontsize=15, fontweight="bold", pad=16)

    steps = [
        (5, 12.6, "Start"),
        (5, 11.0, "Upload Image"),
        (5, 9.4, "Gatekeeper Prediction"),
        (5, 7.8, "Valid livestock?"),
        (5, 6.2, "Breed Classification"),
        (5, 4.6, "ARR + Temp Fusion"),
        (5, 3.0, "Top-3 Output + Graphs"),
        (5, 1.4, "Generate PDF Report"),
    ]

    for x, y, text in steps:
        patch = FancyBboxPatch((x - 1.9, y - 0.45), 3.8, 0.9, boxstyle="round,pad=0.03,rounding_size=0.08", linewidth=1.2, edgecolor="#2a5d84", facecolor="#f1f7ff")
        ax.add_patch(patch)
        ax.text(x, y, text, ha="center", va="center", fontsize=10)

    for idx in range(len(steps) - 1):
        ax.add_patch(FancyArrowPatch((5, steps[idx][1] - 0.45), (5, steps[idx + 1][1] + 0.45), arrowstyle="->", mutation_scale=13, linewidth=1.2))

    ax.text(7.2, 7.8, "No -> Reject Image", fontsize=9, color="#9c1c1c")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_project_graphs(pdf):
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27), dpi=240)
    fig.suptitle("Project Graphs and Analytics", fontsize=15, fontweight="bold")

    weights = ["ARR", "Transformer"]
    values = [0.60, 0.40]
    axes[0, 0].bar(weights, values, color=["#1f77b4", "#ff7f0e"])
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_title("Fusion Branch Weights")
    axes[0, 0].set_ylabel("Weight")

    thresholds = ["Gatekeeper", "Breed Min Confidence"]
    t_values = [0.60, 0.35]
    axes[0, 1].bar(thresholds, t_values, color=["#2ca02c", "#9467bd"])
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set_title("Decision Thresholds")

    stages = ["Base", "Transformer", "ARR", "Fusion"]
    demo_scores = [0.63, 0.66, 0.69, 0.72]
    axes[1, 0].plot(stages, demo_scores, marker="o", linewidth=2.2, color="#0f4c81")
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_title("Representative Confidence Trend")
    axes[1, 0].set_ylabel("Score")
    axes[1, 0].grid(alpha=0.25)

    components = ["Backend", "Frontend", "Model", "Reporting"]
    complexity = [25, 20, 40, 15]
    axes[1, 1].pie(complexity, labels=components, autopct="%1.0f%%", startangle=130)
    axes[1, 1].set_title("Module Contribution Share")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_conclusion_page(pdf):
    fig = plt.figure(figsize=(8.27, 11.69), dpi=240)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.95, "CONCLUSION AND FUTURE SCOPE", ha="center", fontsize=15, fontweight="bold")
    conclusion = (
        "The proposed system successfully automates cattle and buffalo breed recognition using a robust two-stage deep "
        "learning pipeline. The gatekeeper model improves input quality control, while ARR and temperature-based fusion "
        "enhance confidence reliability. The Streamlit interface improves usability and demonstration quality for academic "
        "evaluation.\n\n"
        "Future work may include larger breed coverage, mobile deployment, object detection for challenging backgrounds, "
        "and cloud-based scalable inference."
    )
    ax.text(0.08, 0.82, conclusion, fontsize=11, va="top", wrap=True, linespacing=1.5)
    ax.text(0.08, 0.50, "References:", fontsize=12, fontweight="bold")
    ax.text(0.08, 0.46, "1. EfficientNet (Tan & Le, ICML 2019)", fontsize=10)
    ax.text(0.08, 0.43, "2. PyTorch Documentation", fontsize=10)
    ax.text(0.08, 0.40, "3. Flask Documentation", fontsize=10)
    ax.text(0.08, 0.37, "4. Streamlit Documentation", fontsize=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main():
    with PdfPages(OUTPUT_FILE) as pdf:
        add_cover_page(pdf)
        add_certificate_page(pdf)
        add_abstract_page(pdf)
        add_architecture_diagram(pdf)
        add_flowchart_diagram(pdf)
        add_project_graphs(pdf)
        add_conclusion_page(pdf)
    print(f"Generated {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
