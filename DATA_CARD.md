# FreeTextEventBench Data Card

- **Coverage**: 8 hourly airport forecasting tasks (wind speed & temperature at `ORD`, `SFO`, `JFK`, `DEN`) across calendar year 2024.
- **Text Stream**: 5,118 authentic National Weather Service (NWS) Area Forecast Discussions (Short-Term & Near-Term sections).
- **Strict Publication-Time Causality**: Lookback `L = 36 h` ending at `origin - 2 h`, forecast horizon `H = 6 h`, bulletin `issue_time + 30 min < origin`, staleness `<= 12 h`, and `24 h` train/val/test split buffers.
- **Encoding**: Local `BAAI/bge-m3` with train-only 128-d PCA and zero regex numeric extraction.
- **License**: Public domain U.S. NWS/ASOS observations; benchmark scripts under MIT License.
