# Comparing optimizers for handwritten digit recognition

This project asks two questions. Does a small CNN recognize handwritten digits better than a basic neural network? When we keep that CNN the same, which optimizer gets it to higher accuracy in five passes through the data?

## Run the project

Use Python 3.11. First download the packages, then start the experiment. The first run also downloads MNIST. Training runs on the CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
```

The saved results came from PyTorch 2.8.0 on Windows using the CPU. Run time depends on the computer.

## Experiment

- **Input and output.** Read a 28 x 28 grayscale image and predict a digit from 0 to 9.
- **Data.** Take 54,000 images for training and 6,000 for validation from the official training set. Use the official 10,000 test images for the final comparison. Divide pixel values by 255.
- **Baseline.** Flatten the image, then use one layer with 64 hidden units. Train with Adam.
- **CNN.** Use two convolution layers with 8 and 16 filters, pooling after each one, and a final layer that gives ten digit scores.
- **Optimizer comparison.** CNN + Adam is the reference. Compare it with plain SGD, SGD with momentum, and RMSprop. All four CNN runs start with the same weights, see the same batch order and use five epochs and a batch size of 128. The scripts records the learning rates used for each optimizer.
- **Evaluation.** Check validation accuracy after every epoch. Report test accuracy after epoch 5 for every run. Choose the CNN used in the error examples by final validation accuracy.

## Results after five epochs

| Run | Validation accuracy | Test accuracy |
|---|---:|---:|
| Basic network + Adam | 96.03% | 96.31% |
| CNN + Adam | 97.78% | 97.98% |
| CNN + plain SGD | 97.17% | 97.69% |
| CNN + SGD with momentum | 97.93% | 98.23% |
| CNN + RMSprop | 97.73% | 98.28% |

Momentum gave the highest final validation score. RMSprop got the highest test score, five correct images ahead of momentum out of 10,000. These scores come from one seed and five epochs.

## Files

- `train.py` runs the complete experiment.
- `results/metrics.csv` contains validation and test scores, learning rates and time spent on training batches.
- `results/learning_curves.csv` and `results/validation_accuracy.png` show learning across the five epochs.
- `results/test_predictions.csv`, `results/wrong_predictions.png` and `results/top_mistakes.csv` show where the models went wrong.
- `output/` contains the report and the group presentation.
- `VIVA_GUIDE.md` has a suggested speaking order and practice answers.

The program downloads [MNIST from the Keras dataset loader](https://keras.io/api/datasets/mnist/). The sample digits in the error gallery come from MNIST by Yann LeCun and Corinna Cortes, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The gallery adds the true and predicted labels to those images.
