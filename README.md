# Earbud classification

A small convolutional neural network, written in PyTorch, that looks at a photo of Samsung Galaxy earbuds and predicts which of six models it shows: Buds 2, Buds 2 Pro, Buds 3, Buds 3 Pro, Buds FE or Buds Live.

I built this for my EPQ (graded A*), including the dataset.

## Result

The final model reached **73.9% accuracy on the test set** (823 images) after 20 epochs. Guessing at random between six classes would give about 17%.

![Loss and accuracy per epoch](images/training_curves.png)

Here it is on a photo I took myself of the Buds FE. It got it right, with 80.5% confidence:

![Buds FE photo, predicted as buds_fe](images/example_prediction.png)

## Dataset

I collected the photos myself from the web (YouTube, Reddit, Twitter, blogs and articles), cleaned them by hand, and labelled them in Roboflow.

| Class | Training | Test |
|---|---|---|
| Buds 2 | 2,190 | 84 |
| Buds 2 Pro | 2,205 | 78 |
| Buds 3 | 1,350 | 175 |
| Buds 3 Pro | 1,359 | 201 |
| Buds FE | 1,407 | 178 |
| Buds Live | 2,265 | 107 |
| **Total** | **10,776** | **823** |

These are the counts in the Roboflow export used by the final notebook.

The images are not included because they belong to their original owners. Sample photos from the dataset have been removed from the notebook outputs for the same reason.

## Model

`TinyVGGNorm`: two convolutional blocks and a small classifier, taking 64x64 colour images. It uses batch normalisation and dropout (0.2).

Training used Adam (learning rate 0.001, weight decay 0.0001), batch size 16, label smoothing of 0.1, and class weights because some classes have fewer photos.

## How it developed

Each notebook in `iterations/` tries several models. This table shows the one with the best final-epoch test accuracy in each.

| Notebook | What I tried | Best model | Test accuracy |
|---|---|---|---|
| v0 | Baseline TinyVGG; number of epochs and hidden units | `model_0_2` | 72.3% * |
| v1 | New dataset version; SGD vs Adam | `model_1_7` | 65.2% |
| v2 | Another dataset version; class weights and dropout | `model_2_2_weighted` | 68.8% |
| v3 | Back to the first dataset version, with weights and dropout | `model_3_1_dropout` | 72.8% * |
| v4 | Batch size, label smoothing, batch normalisation, weight decay | `model_4_2_1` | 69.9% |
| **Final** | TinyVGGNorm with the settings above | | **73.9%** |

\* v0 and v3 used an earlier, slightly smaller dataset version (783 test images), so their scores are not directly comparable with the others.

## Limitations

- I compared models using the test set and had no separate validation set, so 73.9% is probably a little optimistic.
- Results change between runs. My notes in the final notebook give a range of 68% to 74% test accuracy.
- The confusion matrices in the notebooks use the **training** images, not the test images. The final one shows about 87% correct, so the model does noticeably better on photos it has already seen.

## Running it

The notebooks were made in Google Colab with a GPU.

1. Open `earbud_model_final.ipynb` in Colab.
2. To use your own photos, skip sections 0.2 to 0.4 and arrange them like this:

```
epq-dataset/
  train/
    buds_2/
    buds_2_pro/
    buds_3/
    buds_3_pro/
    buds_fe/
    buds_live/
  test/
    (same six folders)
```

3. Update the class counts in section 2.1 to match your own data.

Sections 0.2 to 0.4 download my dataset from Roboflow. They need a key with access to it, saved as a Colab secret called `ROBOFLOW_API_KEY`.
