# kerr ring receiver

my advanced problem for enee 789p: a weak pulse is sent positive or negative through a pumped kerr ring, and i asked how many photons it needs before homodyne detectors get the sign right 99 % of the time.

with the sign on one line only, the ring never beats the same chip without the ring, in any of the 75 settings i tried.

with the sign on line +4 and its mirror line −4 together, and the right phase, the ring wins once less than 70.5 % of the light survives after it: 2.467 photons instead of 2.706 at half the light lost, as the budget figure shows.

four nonlinear 128-line checks agree with the gaussian prediction, as the shots figure shows.

the pump costs about a billion times more energy than the photons it saves, so this is not an energy saving.

the report is in `report/`. the results are in release data-v1, the figures in figures-v1 and the rendered report in reports-v1.

## reproducing it

you need linux, [uv](https://docs.astral.sh/uv/) (it installs python 3.13 and the exact package versions) and the github command line tool `gh`, logged in. rendering the report also needs quarto and xelatex.

```bash
git clone https://github.com/anishgoyal1108/kerr-ring-receiver
cd kerr-ring-receiver
uv venv
uv pip install -r requirements.lock
./fetch_upstream.sh            # download the results of data-v1, check and unpack them
reproduce/report.sh --quick    # the tests, then everything but the nonlinear runs (a few minutes)
reproduce/report.sh            # everything from scratch (roughly 2.5 h on 16 cores)
reproduce/render.sh            # the report
```

`reproduce/report.sh` writes to `runs/report/` and compares what every script prints with the released logs line by line, and the figures with the released ones. if a full run stops, `reproduce/report.sh --resume` continues it.

## what is where

- `ringbudget/`: the gaussian channel of the ring and the homodyne receiver. the report imports it
- `s01_single_line.py`: 75 settings with the sign on one line
- `s02_solvers.py`: two solvers that don't share code with `ringbudget`
- `s03_ensembles.py`, `s04_kick_bias.py`: the nonlinear runs with the sign on one line, and where the vacuum goes in a time step
- `s05_two_line_check.py`: the four nonlinear checks with the sign on both lines
- `s06_budgets.py`: the photon budgets, the crossover and the helstrom bounds
- `s07_device_numbers.py`: published coupling rates, how far the phase may drift, and the pump
- `s08_comb_background.py`: the pair model on a roll pattern
- `s09_figures.py`: the figures of the results section
- `examples/`: the course amplifier, laboratory units, and a pump history of your own (`ex3_supplied_trajectory.py --history`, a csv with columns `tau,psi_re,psi_im`)
