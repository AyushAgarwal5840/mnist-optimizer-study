"""Build the four-page report after running train.py. Requires reportlab."""

import csv
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)


def rows(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


scores = rows("metrics.csv")
history = rows("learning_curves.csv")
mistakes = rows("top_mistakes.csv")
baseline, reference = scores[:2]
selected = max(scores[1:], key=lambda row: float(row["final_validation_accuracy"]))
highest_test = max(scores[1:], key=lambda row: float(row["test_accuracy"]))
assert selected["run"] == mistakes[0]["run"]
gain = (float(reference["test_accuracy"]) - float(baseline["test_accuracy"])) * 100
width = 495
ink, muted, accent = "#172C40", "#485B6C", "#087873"
body = ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=16,
                      spaceAfter=9, textColor=colors.HexColor(ink))
heading = ParagraphStyle("heading", parent=body, fontName="Helvetica-Bold", fontSize=14,
                         leading=18, spaceBefore=8, spaceAfter=7)
title = ParagraphStyle("title", parent=heading, fontSize=25, leading=29, spaceAfter=14)
small = ParagraphStyle("small", parent=body, fontSize=9, leading=13,
                       textColor=colors.HexColor(muted))
label = ParagraphStyle("label", parent=small, fontName="Helvetica-Bold",
                       textColor=colors.HexColor(accent), spaceAfter=10)
cell = ParagraphStyle("cell", parent=small, textColor=colors.HexColor(ink), spaceAfter=0)
table_header = ParagraphStyle("table header", parent=cell, fontName="Helvetica-Bold",
                              textColor=colors.white)
story = []


def add(text, style=body):
    story.append(Paragraph(text, style))


def table(headers, data, widths):
    values = [[Paragraph(str(text), table_header) for text in headers]]
    values.extend([[Paragraph(str(text), cell) for text in row] for row in data])
    table_obj = Table(values, colWidths=widths, hAlign="LEFT")
    table_obj.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(ink)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EAF4F3"), colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.extend([table_obj, Spacer(1, 9)])


def image(filename, height, caption):
    story.append(Image(str(RESULTS / filename), width=width, height=height, hAlign="LEFT"))
    add(caption, small)


def pct(value):
    return f"{float(value):.2%}"


def val_at(name, epoch):
    return next(row["validation_accuracy"] for row in history
                if row["run"] == name and int(row["epoch"]) == epoch)


add("DEEP LEARNING PROJECT", label)
add("Comparing Optimizers for<br/>Handwritten Digit Recognition", title)
table(["Group member", "Roll number"], [
    ["Ayush Agarwal", "24UCS094"], ["Adeshwar Singh", "24UCS096"], ["Ishit Govil", "24UCS111"],
], [320, 175])
add("1. Problem", heading)
add("The task is to look at a picture of a handwritten digit and predict its label from 0 to 9. "
    "We asked whether a small convolutional neural network (CNN) beats a basic network. Then we "
    "used the same CNN to see how four ways of updating its weights affect learning.")
add("2. Dataset", heading)
add("MNIST contains 70,000 grayscale digit images [1]. Each image is 28 by 28 pixels. We used the "
    "official test set and split the 60,000 training images into training and validation sets with seed 42. "
    "We divided each pixel by 255 to scale its value to 0-1.")
table(["Split", "Images", "How we used it"], [
    ["Training", "54,000", "Update the model weights"],
    ["Validation", "6,000", "Measure accuracy after each epoch"],
    ["Test", "10,000", "Measure final accuracy after training"],
], [105, 75, 315])
add("3. Models", heading)
table(["Model", "Design", "Parameters"], [
    ["Basic network", "Flatten the image, use 64 hidden units with ReLU, and output 10 digit scores.",
     f"{int(baseline['parameters']):,}"],
    ["Small CNN", "Use two convolution layers with 8 and 16 filters, with ReLU and pooling after each. "
     "Flatten the result and output 10 digit scores.", f"{int(reference['parameters']):,}"],
], [108, 297, 90])
add("The CNN learns patterns among nearby pixels, such as short lines and curves. "
    "Both models use Adam for the baseline comparison.")

story.append(PageBreak())
add("4. How We Compared the Optimizers", title)
add("An optimizer controls the weight update after the model measures its error on a batch. "
    "Adam is our reference. We trained three more CNNs, changing the optimizer setup each time [2].")
table(["Run", "Starting learning rate", "How it updates"], [
    ["Reference - Adam", "0.001", "Uses a moving average of the gradient and its squared size."],
    ["Experiment 1 - SGD", "0.05", "Steps in the direction that reduces the current batch's error."],
    ["Experiment 2 - SGD with momentum", "0.05", "Keeps part of the previous direction (momentum 0.9)."],
    ["Experiment 3 - RMSprop", "0.001", "Adjusts each step using a moving average of squared gradients."],
], [153, 102, 240])
add("All four CNN runs began with the same weights and saw the same images in the same batch order. "
    "They used cross-entropy loss, batch size 128 and five epochs. An epoch is one pass through the "
    "training set. We used fixed learning rates chosen before the runs. The rates are part of the "
    "optimizer setup, so our conclusions apply to these settings.")
add("Validation accuracy by epoch", heading)
image("validation_accuracy.png", width * 3.6 / 8,
      "Figure 1. Validation accuracy shows how each optimizer learned over five epochs. "
      "Every point measures accuracy on the same 6,000 images.")
add(f"At epoch 1, plain SGD reached {pct(val_at('CNN + SGD', 1))} and SGD with momentum reached "
    f"{pct(val_at('CNN + SGD momentum', 1))}. This pair used the same learning rate, so the early "
    "difference in this comparison shows the effect of enabling momentum.")

story.append(PageBreak())
add("5. Results and Wrong Predictions", title)
table(["Run", "Final validation", "Test accuracy", "Correct / 10,000", "First epoch at 95% val."], [
    [row["run"], pct(row["final_validation_accuracy"]), pct(row["test_accuracy"]),
     f"{int(row['test_correct']):,}", row["first_epoch_at_95pct"] or "Not reached"]
    for row in scores
], [151, 80, 80, 90, 94])
add("We scored each model on the same test set after epoch 5. The last column measures learning "
    "speed by how many passes through the training data it took to reach 95% validation accuracy.")
add(f"With Adam on both models, the CNN scored {pct(reference['test_accuracy'])} and the basic network "
    f"scored {pct(baseline['test_accuracy'])}. The CNN gained {gain:.2f} percentage points.")
add("Error examples", heading)
image("wrong_predictions.png", width * 3.8 / 8,
      f"Figure 2. Eight test mistakes made by {selected['run']}, selected using final validation accuracy. "
      "True is the correct digit, and Pred. is what the CNN predicted.")
first = mistakes[0]
add(f"The most frequent wrong pair for this CNN was a true {first['actual']} predicted as "
    f"{first['predicted']} ({first['count']} times). Inspecting individual images shows where the "
    "network still confuses handwritten shapes.")

story.append(PageBreak())
add("6. Discussion and Conclusion", title)
add(f"{selected['run']} had the highest final validation accuracy "
    f"({pct(selected['final_validation_accuracy'])}). {highest_test['run']} had the highest observed "
    f"test accuracy among the CNN runs ({pct(highest_test['test_accuracy'])}). We chose the run for "
    "the error examples using validation accuracy.")
add("The graphs and the test table answer different questions. The graph shows how quickly each "
    "optimizer improved during training. The test score shows how well its final model read separate "
    "images. The conclusion applies to one data split, one seed and five epochs. A longer run, different "
    "learning rates or more random seeds could change the ranking.")
add("7. Project Contributions", heading)
add("We implemented a basic network and a small CNN, ran three optimizer comparisons against the Adam "
    "reference, and saved the scores for each epoch and the individual test predictions. The error "
    "examples show specific cases where the selected CNN struggled.")
add("8. Reproducing the Experiment", heading)
add("The accompanying repository includes a README, the training script and pinned package versions. "
    "Use Python 3.11, install requirements.txt, and run train.py. The script downloads MNIST, trains all "
    "five runs on the CPU and writes scores, predictions and figures to the results folder.")
add("References", heading)
add('[1] <link href="https://keras.io/api/datasets/mnist/" color="#087873">Keras. MNIST digits classification dataset.</link>', small)
add('[2] <link href="https://docs.pytorch.org/docs/2.8/optim.html" color="#087873">PyTorch. Optimization algorithms.</link>', small)
add('The digit images in Figure 2 come from MNIST by Yann LeCun and Corinna Cortes '
    '(<link href="https://creativecommons.org/licenses/by-sa/3.0/" color="#087873">CC BY-SA 3.0</link>). '
    'We added prediction labels to make the error gallery.', small)


def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor("#D0DCE1"))
    canvas.line(50, 39, A4[0] - 50, 39)
    canvas.setFillColor(colors.HexColor(muted))
    canvas.setFont("Helvetica", 8.5)
    canvas.drawString(50, 25, "DEEP LEARNING PROJECT  /  MNIST OPTIMIZER STUDY")
    canvas.drawRightString(A4[0] - 50, 25, str(doc.page))


document = SimpleDocTemplate(str(OUT / "MNIST_Optimizer_Study_Report.pdf"), pagesize=A4,
                             leftMargin=44, rightMargin=44, topMargin=40, bottomMargin=52,
                             title="Comparing Optimizers for Handwritten Digit Recognition",
                             author="Ayush Agarwal, Adeshwar Singh, Ishit Govil")
document.build(story, onFirstPage=footer, onLaterPages=footer)
