#!/usr/bin/env python3
"""Create the engineering-decisions PDF for the 14-run regression screen."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "output/pdf/weight_regression_experiment_engineering_decisions.pdf"

INK = colors.HexColor("#172126")
MUTED = colors.HexColor("#5C6B73")
GREEN = colors.HexColor("#147D64")
PALE_GREEN = colors.HexColor("#E7F3EF")
BLUE = colors.HexColor("#2D6FA3")
PALE_BLUE = colors.HexColor("#EAF2F8")
AMBER = colors.HexColor("#D88B1F")
PALE_AMBER = colors.HexColor("#FFF4DD")
GRID = colors.HexColor("#D7DEE2")
LIGHT = colors.HexColor("#F6F8F9")


def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def styled_table(data, widths, *, header_color=INK, font_size=7.4) -> Table:
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_color),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 2.2),
                ("GRID", (0, 0), (-1, -1), 0.35, GRID),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    for row in range(1, len(data)):
        if row % 2 == 0:
            table.setStyle(TableStyle([("BACKGROUND", (0, row), (-1, row), LIGHT)]))
    return table


def page_frame(canvas, doc) -> None:
    canvas.saveState()
    width, height = landscape(letter)
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(36, height - 28, width - 36, height - 28)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(36, 18, "Global Farm Loss Tool | Weight regression engineering record")
    canvas.drawRightString(width - 36, 18, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> Path:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=26,
        textColor=INK,
        alignment=TA_LEFT,
        spaceAfter=7,
    )
    subtitle = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=14,
        textColor=MUTED,
        spaceAfter=12,
    )
    heading = ParagraphStyle(
        "Heading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=GREEN,
        spaceBefore=5,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=8.4,
        leading=11.5,
        textColor=INK,
        spaceAfter=5,
    )
    small = ParagraphStyle(
        "Small",
        parent=body,
        fontSize=7.2,
        leading=9.2,
    )
    callout = ParagraphStyle(
        "Callout",
        parent=body,
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=INK,
        backColor=PALE_AMBER,
        borderColor=AMBER,
        borderWidth=0.7,
        borderPadding=7,
        spaceAfter=10,
    )
    cell = ParagraphStyle("Cell", parent=small, spaceAfter=0)
    cell_bold = ParagraphStyle("CellBold", parent=cell, fontName="Helvetica-Bold")

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=landscape(letter),
        rightMargin=36,
        leftMargin=36,
        topMargin=38,
        bottomMargin=30,
        title="Weight Regression Experiment Engineering Decisions",
        author="Global Farm Loss Tool",
        subject="Hyperparameters and data design for the 14-run three-epoch screen",
    )
    story = []
    story.append(paragraph("Weight Regression Experimental Screen", title))
    story.append(
        paragraph(
            "Engineering decisions for 14 three-epoch track-regression experiments | "
            "Prepared December 1, 2026",
            subtitle,
        )
    )
    story.append(
        paragraph(
            "Purpose: compare two pretrained visual encoders across seven controlled data regimes, "
            "then use internal validation results to decide whether longer training or limited "
            "hyperparameter adjustment is justified. The locked 13-berry final test set is not used "
            "in this screen.",
            callout,
        )
    )
    story.append(paragraph("Architectures", heading))
    architecture_data = [
        ["Architecture", "Pretraining", "Frame input", "Frozen output", "Shared track head"],
        [
            paragraph("ConvNeXt-Tiny", cell_bold),
            paragraph("torchvision ImageNet-1K V1", cell),
            paragraph("224 x 224", cell),
            paragraph("768-D frame embedding", cell),
            paragraph("Mean + max + learned-attention pooling, then regression MLP", cell),
        ],
        [
            paragraph("DINOv2 ViT-S/14", cell_bold),
            paragraph("LVD-142M self-supervised checkpoint", cell),
            paragraph("518 x 518", cell),
            paragraph("384-D frame embedding", cell),
            paragraph("Identical pooling and regression-head design", cell),
        ],
    ]
    story.append(styled_table(architecture_data, [1.15 * inch, 1.75 * inch, 0.85 * inch, 1.35 * inch, 4.2 * inch], header_color=BLUE))
    story.append(Spacer(1, 9))
    story.append(paragraph("Frozen data regimes", heading))
    regime_data = [["Regime", "Ground truth", "Pseudo", "Total berries", "Internal train", "Tripled train", "Validation"]]
    values = [
        (1, 50, 0, 50, 40, 120, 10),
        (2, 50, 50, 100, 80, 240, 20),
        (3, 50, 100, 150, 120, 360, 30),
        (4, 50, 200, 250, 200, 600, 50),
        (5, 50, 300, 350, 280, 840, 70),
        (6, 50, 379, 429, 343, 1029, 86),
        (7, 0, 429, 429, 343, 1029, 86),
    ]
    regime_data.extend([[str(value) for value in row] for row in values])
    story.append(styled_table(regime_data, [0.65 * inch, 1.05 * inch, 0.75 * inch, 1.05 * inch, 1.05 * inch, 1.05 * inch, 0.9 * inch], header_color=GREEN, font_size=8))
    story.append(
        paragraph(
            "Regimes 6 and 7 deliberately contain the same number of berries. Regime 7 replaces "
            "50 measured berries with the last 50 pseudo-labeled berries, isolating label-source "
            "quality at fixed sample count.",
            small,
        )
    )
    story.append(PageBreak())

    story.append(paragraph("Training and regularization decisions", title))
    decision_rows = [
        ("Encoder behavior", "Frozen for all 14 experiments; frame features are cached once per architecture."),
        ("Training unit", "One physical strawberry track. All valid frame observations are pooled before one weight prediction."),
        ("Training loss", "Mean absolute error (MAE) on standardized training targets."),
        ("Target standardization", "Mean and population standard deviation computed from each regime's internal-training berries only; predictions are converted back to grams for metrics."),
        ("Optimizer", "AdamW."),
        ("Learning rate", "3e-4, fixed. No learning-rate scheduler during this screen."),
        ("Weight decay", "1e-4 on all trainable pooling and regression-head parameters."),
        ("Dropout", "0.30 in the regression MLP."),
        ("Gradient clipping", "Global gradient norm capped at 1.0 after backpropagation."),
        ("Epoch budget", "3 epochs per experiment; all epoch checkpoints retained."),
        ("Track batch size", "8 augmented track instances."),
        ("Attention network", "Input -> 128-unit tanh layer -> one frame score; softmax across valid frames."),
        ("Regression MLP", "LayerNorm -> 256-unit linear layer -> GELU -> dropout -> one standardized weight."),
        ("Random seed", "20261201; regime index is added for model initialization and data shuffling."),
        ("Checkpoint selection", "Lowest internal-validation MAE in grams among epochs 1-3."),
        ("Early stopping", "Not applied because the initial screen has only three epochs."),
    ]
    decisions = [["Decision", "Frozen specification"]] + [
        [paragraph(name, cell_bold), paragraph(value, cell)] for name, value in decision_rows
    ]
    story.append(styled_table(decisions, [1.75 * inch, 7.55 * inch], header_color=INK, font_size=7.2))
    story.append(PageBreak())

    story.append(paragraph("Inputs, augmentation, and evaluation", title))
    left_content = [
        paragraph("Image preparation", heading),
        paragraph(
            "Each frame uses the exact detector or ground-truth box crop with no scene-context "
            "padding. The crop is padded to a square using the encoder's mean RGB value, resized "
            "without changing aspect ratio, converted to a tensor, and normalized with the "
            "encoder's pretrained mean and standard deviation.",
            body,
        ),
        paragraph("Uniform three-way augmentation", heading),
        paragraph(
            "Every internal-training berry contributes exactly three complete track instances: "
            "(1) original frames, (2) horizontally flipped frames, and (3) frames rotated by one "
            "berry-specific angle sampled uniformly from -5 to +5 degrees. The fixed seed makes "
            "the angle reproducible, and the same angle is used for all frames of a berry. "
            "Validation berries are never augmented.",
            body,
        ),
        paragraph("Geometry metadata", heading),
        paragraph(
            "Four per-frame values are concatenated to the visual embedding: normalized box width, "
            "normalized box height, box-area fraction, and box aspect ratio. Each is standardized "
            "using internal-training observations only. This preserves apparent-size information "
            "that resizing would otherwise erase.",
            body,
        ),
    ]
    right_content = [
        paragraph("Pooling and prediction", heading),
        paragraph(
            "All frame embeddings in a track contribute. Masked mean pooling captures the typical "
            "view, masked maximum pooling preserves strongly expressed features, and learned "
            "attention allows clearer or more informative views to receive greater weight. The "
            "three pooled vectors are concatenated before regression.",
            body,
        ),
        paragraph("Per-epoch reporting", heading),
        paragraph(
            "Optimization uses all three augmented training instances. Reported train metrics are "
            "computed once per unique training berry using original frames only. Validation metrics "
            "are computed once per validation berry using original frames only. Reported measures: "
            "MAE, RMSE, mean signed error, and R-squared, all with predictions converted to grams.",
            body,
        ),
        paragraph("Leakage controls", heading),
        paragraph(
            "Physical-berry identity is the split unit. Known pseudo-label duplicates of measured "
            "berries were removed. Regime splits are frozen and shared by both architectures. "
            "Target and geometry normalization use internal-training data only. The 13 measured "
            "final-test berries remain unopened until model selection is complete.",
            body,
        ),
    ]
    two_column = Table([[left_content, right_content]], colWidths=[4.58 * inch, 4.58 * inch])
    two_column.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (0, 0), 14),
                ("LEFTPADDING", (1, 0), (1, 0), 14),
                ("RIGHTPADDING", (1, 0), (-1, -1), 0),
                ("LINEBEFORE", (1, 0), (1, 0), 0.5, GRID),
            ]
        )
    )
    story.append(two_column)
    story.append(Spacer(1, 8))
    outputs = [
        ["Artifact", "Contents"],
        ["Feature cache", "Three frozen frame embeddings per observation and encoder."],
        ["Epoch checkpoints", "All 42 checkpoints per architecture pair: 14 runs x 3 epochs."],
        ["Prediction CSVs", "Berry-level original-view train and validation predictions for every epoch."],
        ["Final scorecard", "One row per run using its lowest-validation-MAE epoch; final test excluded."],
    ]
    story.append(KeepTogether([paragraph("Saved outputs", heading), styled_table(outputs, [1.75 * inch, 7.55 * inch], header_color=AMBER, font_size=7.8)]))

    doc.build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    return OUTPUT


if __name__ == "__main__":
    print(build_pdf())
