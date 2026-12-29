## whisper-onnx compared with sarvam

| Language | Clips | Words | sarvam WER | whisper-onnx WER | WER gap (whisper-onnx - sarvam) | sarvam CER | whisper-onnx CER |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: |
| en | 10 | 254 | 0.079 [0.036, 0.115] | 0.079 [0.035, 0.120] | 0.000 [-0.021, 0.012] | 0.035 | 0.041 |
| hi | 6 | 156 | 0.109 [0.043, 0.190] | 0.615 [0.512, 0.739] | 0.506 [0.405, 0.649] | 0.039 | 0.324 |
| all | 16 | 410 | 0.090 [0.053, 0.128] | 0.283 [0.152, 0.437] | 0.193 [0.069, 0.345] | 0.037 | 0.139 |

Brackets are 95% percentile bootstrap intervals over clips (10,000 resamples, seed 13).
