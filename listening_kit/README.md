# Listening kit

The listening test for RQ3, "Does it sound the same to the human ear?". Open `listening_test.html` in a browser, play each 8-second clip, answer **Real tape**, **Tape-like effects** or **Digital**, and press **Save answers (CSV)**. Put the saved file in `listening_responses/` and run `mise run listening-analyze`.

The 40 clips are shuffled and loudness-matched, 8 from each condition: clean MUSDB18 song, the Optuna effects chain, the CHOW Tape plugin, real Akai tape and the Akai tape's clean input. The 16 Akai clips (real tape and its clean input, half at each tape speed) are short instrumental passages from the Aalto dataset's test recordings; the other 24 are MUSDB18-HQ test songs, and the CHOW Tape clips are those songs run through the plugin. Clip names are random; the answer key (`outputs/rq3/key.csv`) is kept out of the repository so the page does not give the answers away. The clips themselves are not in the repository (MUSDB18 may not be redistributed); `mise run listening-kit` builds them in `stimuli/` from the datasets.

## Credits

The clips are built from:

- **Akai tape and its clean input:** Magnetic Tape Recorder Dataset v1.1.0, Aalto University (Mikkonen, Wright, Moliner & Välimäki, 2023), [doi:10.5281/zenodo.8085482](https://doi.org/10.5281/zenodo.8085482), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Clips are 8-second excerpts, loudness-normalized, with short fades.
- **Clean, Optuna-chain and CHOW Tape songs:** excerpts of MUSDB18-HQ (Rafii, Liutkus, Stöter, Mimilakis & Bittner, 2019), [doi:10.5281/zenodo.3338373](https://doi.org/10.5281/zenodo.3338373), for educational, non-commercial use only. The songs belong to their artists.
- **CHOW Tape:** CHOW Tape Model 2.11.4 by Jatin Chowdhury, https://github.com/jatinchowdhury18/AnalogTapeModel, at its default settings.
