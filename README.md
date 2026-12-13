# Whisper-small fine-tuned for Malayalam

## Why
I tried a voice app that recognised only Hindi, English and Tamil. Malayalam was missing,
and I have seen gaps in it in ChatGPT and Gemini too.

## Run it (Google Colab, T4 GPU)
Upload this folder, then:

    !pip install -r requirements.txt
    !python train.py
    !python demo.py

Colab deletes files when the session ends: download `whisper-small-ml/`, `results.json`
and `loss_curves.png`, or work from a mounted Google Drive.

Training: 1500 steps on a Colab GPU.

## Data
[vrclc/openslr63](https://huggingface.co/datasets/vrclc/openslr63): OpenSLR SLR63 Malayalam
speech from Google, split so test speakers are not in train. See the dataset card for licence.

## Results (test set)
| | WER | CER |
|---|---|---|
| Whisper-small | 202.5% | 130.3% |
| Fine-tuned | 83.7% | 31.5% |

## Demo
Original Whisper-small (top) and the fine-tuned model (bottom) on my own voice.

![Test 1](demo-1.png)
![Test 2](demo-2.png)

## Where it fails
In early tests with my own voice, the fine-tuned model wrote Malayalam where the original used
English letters or Hindi script. It still confused similar-sounding letters, such as ഖ/ഗ and വ/ഭ.
This is a very small test.

The word error rate is still too high for real use.

## Limits
Read sentences, not natural conversation. Other Malayalam Whisper fine-tunes already exist;
this is my own learning build.
