# kerr ring receiver

my advanced problem for enee 789p: a weak pulse is sent positive or negative through a pumped kerr ring, and i asked how many photons it needs before homodyne detectors get the sign right 99 % of the time.

with the sign on one line only, the ring never beats the same chip without the ring, in any of the 75 settings i tried.

with the sign on line +4 and its mirror line −4 together, and the right phase, the ring wins once less than 70.5 % of the light survives after it: 2.467 photons instead of 2.706 at half the light lost, as the budget figure shows.

four nonlinear 128-line checks agree with the gaussian prediction, as the shots figure shows.

the pump costs about a billion times more energy than the photons it saves, so this is not an energy saving.

the report is in `report/`, and its first appendix says how to reproduce everything. the results are in release data-v1, the figures in figures-v1 and the rendered report in reports-v1.

```bash
uv venv && uv pip install -r requirements.lock
./fetch_upstream.sh
reproduce/report.sh --quick
```
