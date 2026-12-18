# Continual Learning under Memory Constraints

**Noor Fatima · Independent experimental study · December 2026**

[Open the live demo](https://continual-learning-lab-noor.streamlit.app/) · [View the results](results/summary.csv) · [Explore the analysis](executed_notebooks/Continual_Learning_Phase_6.ipynb)

How many old images should a neural network keep when it learns two new classes at a time? I compared four learning strategies on Split MNIST and Split Fashion-MNIST. At each stage, the model had to choose among all classes it had seen, without a task identifier.

**The CNN reached 95.66% final average accuracy on Split MNIST with 1,000 replay images.** With 500 images, it reached 93.58% while using half the replay storage. The same reduction cost 3.75 percentage points on Split Fashion-MNIST.

![Accuracy rises and forgetting falls as the replay buffer grows](figures/01_replay_capacity.png)

## Research questions

- How well does each strategy preserve earlier knowledge as new classes arrive?
- How much accuracy does each additional increase in replay capacity buy?
- How do the results vary across architectures and datasets, and what are the storage and training costs?

## Experimental design

| Component | Details |
|---|---|
| Learning scenario | Five sequential tasks with two new classes each |
| Architectures | Multilayer perceptron (MLP), 235,146 parameters · Convolutional neural network (CNN), 421,642 parameters |
| Strategies | Naive sequential training, experience replay (ER), online elastic weight consolidation (EWC), learning without forgetting (LwF) |
| ER capacity | 50, 100, 200, 500 or 1,000 images in total across previous classes |
| Runs | 48 validation trials and 96 main runs on NVIDIA Tesla T4 GPUs |
| Measures | Final average accuracy, new-task accuracy, forgetting, backward transfer, extra storage and training time |
| Tools | Python, PyTorch, NumPy, pandas, Matplotlib and Streamlit |

## Final average test accuracy

Each cell averages five equally weighted tasks and three training seeds. The replay numbers give the total number of stored images.

| Configuration | MNIST MLP | MNIST CNN | Fashion-MNIST MLP | Fashion-MNIST CNN |
|---|---:|---:|---:|---:|
| Naive | 19.76% | 19.83% | 19.95% | 19.96% |
| EWC | 19.89% | 19.87% | 19.95% | 19.96% |
| LwF | 19.73% | 19.82% | 19.95% | 19.96% |
| ER 50 | 51.34% | 72.14% | 51.10% | 57.52% |
| ER 100 | 64.85% | 83.30% | 60.99% | 66.16% |
| ER 200 | 77.53% | 89.25% | 69.81% | 71.72% |
| ER 500 | 86.01% | 93.58% | 75.68% | 79.41% |
| ER 1,000 | 88.99% | 95.66% | 79.31% | 83.16% |

[Means and standard deviations](results/summary.csv) · [Individual test runs](results/test_runs.csv) · [Task accuracy matrices](results/accuracy_matrices.csv)

The methods without replay often classified earlier examples as one of the last two classes. For the MNIST CNN, average forgetting fell from 99.91 to 4.93 percentage points with ER 1,000 compared with naive training.

![MNIST CNN confusion matrices](figures/04_confusion.png)

## Explore the app

[Launch the live app](https://continual-learning-lab-noor.streamlit.app/) or download and open [Continual_Learning_Lab.html](Continual_Learning_Lab.html) in your browser for the offline dashboard. Its drawing pad compares two seed-42 MNIST MLPs. The full Streamlit app also lets you test all 32 final seed-42 models using a built-in image or your own upload. The live predictions are single-model outputs. Dashboard metrics aggregate all three seeds.

For local use, open a terminal in the project folder with Python 3.12 and run

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Streamlit Community Cloud, select app.py at the repository root and Python 3.12. The app needs no API keys or GPU.

## Inspect the Colab runs

- [Phase 5 · Experimental log and completion status](executed_notebooks/Continual_Learning_Phase_5.ipynb)
- [Phase 6 · Results tables and five figures](executed_notebooks/Continual_Learning_Phase_6.ipynb)

These copies retain the saved research outputs. Colab session metadata and interactive transfer widgets were removed. The Phase 5 output cell shows the final block. The results folder contains all 96 test runs and 48 tuning trials. Use the clean notebooks below for replication.

## Reproduce the experiments

1. Open the [training notebook](notebooks/Continual_Learning_Phase_5.ipynb) in Google Colab, preferably using a T4. Run all once, save the ZIP and repeat the final cell once per remaining block. Four tuning blocks cover 48 candidates, then twelve blocks cover 96 main runs. Keep the final archive.
2. Open the [analysis notebook](notebooks/Continual_Learning_Phase_6.ipynb) in a fresh Colab session. Upload the final training ZIP when prompted. It checks metrics, settings and checkpoint hashes and exports the tables and figures. Its hardware audit expects Tesla T4 for this study. Adapt the hardware check for a replication on another device.
3. To rebuild the app with your replication, replace the corresponding CSVs in results and run `python prepare.py Phase5_144_of_144.zip`. Use the original checkpoint layout. The example images remain fixed.

## Study design and limitations

Each dataset has 54,000 training, 6,000 validation and 10,000 test images. Five stages introduce consecutive label pairs. The models train for three epochs per task using Adam with a learning rate of 0.001. Seeds are 42, 123 and 2026. EWC and LwF settings were selected on a smaller training subset and one seed. Replay adds 16 stored examples per update from stage 2 onwards. Strategy storage measures retained tensors and excludes optimizer state and temporary allocations.

The class order was fixed, model capacities differ and replay adds computation. The results describe this protocol. Three seeds provide limited evidence about variability. This study compares established methods under a common protocol.

## References and data

- [Three types of incremental learning](https://www.nature.com/articles/s42256-022-00568-3)
- [Learning without Forgetting](https://arxiv.org/abs/1606.09282)
- [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796)
- [On Tiny Episodic Memories in Continual Learning](https://arxiv.org/abs/1902.10486)
- [MNIST](https://www.tensorflow.org/datasets/catalog/mnist) and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). The example file includes one held-out image per class from each dataset.
