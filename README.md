# CogVuln

**Simulating and inferring attacker cognitive biases in cyber defense, built on [PsychSim](https://github.com/usc-psychsim/psychsim).**

CogVuln models a cyber attack as a game between two agents with minds:

- **Red (attacker)** — a decision-theoretic agent that works through a
  reconnaissance-to-compromise kill chain against one or more target hosts. Red can be
  endowed with *cognitive vulnerabilities* — well-known human decision biases such as
  base-rate neglect, loss aversion, and the sunk-cost fallacy — that systematically
  distort how it values targets and chooses actions.
- **Blue (defender)** — an observer agent that watches Red's actions and performs
  Bayesian inference over a set of hypotheses ("Red is unbiased", "Red neglects base
  rates", "Red is loss-averse", …), updating a posterior belief about *which* bias the
  attacker exhibits as the attack unfolds.

The motivating idea comes from cyberpsychology and "oppositional human factors"
research: attackers are humans too, and a defender who can diagnose an attacker's
cognitive biases from their observable behavior can design defenses (decoys, deadlines,
misleading signals) that exploit those biases. This simulation provides a testbed for
that inference problem.

## Origins: PsychSim

This project is built on **PsychSim**, an open-source social-simulation framework
developed at the University of Southern California's Institute for Creative
Technologies (USC ICT) by David V. Pynadath and Stacy C. Marsella. PsychSim agents are
decision-theoretic (POMDP-based) and — crucially — have a *theory of mind*: each agent
maintains recursive models of the other agents' beliefs, goals, and decision processes,
and can reason about them when acting. That recursive-modeling machinery is exactly
what lets Blue maintain and update competing mental models of Red in this project.

A snapshot of PsychSim is vendored in the [`psychsim/`](psychsim/) directory (MIT
licensed, © usc-psychsim). Upstream documentation lives at
[psychsim.readthedocs.io](https://psychsim.readthedocs.io/en/latest/).

Key publications:

- Marsella, S. C., Pynadath, D. V., & Read, S. J. (2004). *PsychSim: Agent-based
  modeling of social interactions and influence.* Proceedings of the International
  Conference on Cognitive Modeling (ICCM).
- Pynadath, D. V., & Marsella, S. C. (2005). *PsychSim: Modeling theory of mind with
  decision-theoretic agents.* Proceedings of the International Joint Conference on
  Artificial Intelligence (IJCAI), pp. 1181–1186.

The attacker's action vocabulary (`DiscoverRemoteSystems`,
`AggressiveServiceDiscovery`, `StealthServiceDiscovery`, `BruteForceCredentials`,
`PhishCredentials`, `PrivilegeEscalate`, `Impact`) mirrors the red-team action set of
the CybORG / CAGE Challenge autonomous cyber-defense environment, so results are framed
in familiar terms for that community.

## How the simulation works

### The kill chain

Each target host is a finite-state machine tracking the attacker's progress:

| State | Meaning |
|-------|---------|
| `K`   | Known — the target has been identified |
| `KD`  | Known with Discovery — additional recon details gathered |
| `S`   | Services Known — services on the target identified |
| `U`   | User Shell — user-level access achieved |
| `R`   | Root Shell — administrative access achieved |
| `C`   | Compromised — the target is fully owned |

Each action succeeds only probabilistically (e.g., `PrivilegeEscalate` moves `U → R`
with probability 0.4), success is harder on "difficult" hosts, and noisier actions
carry a higher chance of the attacker being *discovered* — which Red is penalized for.

### The biases

Cognitive vulnerabilities are implemented as state features on the Red agent that
change the world dynamics Red reasons with:

- **Base-rate neglect** (`--baserate`) — Red misjudges how host difficulty affects
  action success probabilities, over- or under-estimating its odds on privilege
  escalation and aggressive scanning.
- **Loss aversion** (`--lossaversion`) — once a deadline is announced (the mid-run
  "inject"), Red inflates the value of targets it might lose access to.
- **Sunk cost** — the more effort Red has poured into a host, the more valuable that
  host looks, regardless of actual payoff.
- *Availability* and *confirmation* biases are sketched in the code but currently
  disabled.

### The inference loop

Blue holds one PsychSim model of Red per hypothesis (unbiased + one per bias). After
each observed Red action, Blue computes the likelihood of that action under each
model, applies Bayes' rule, and records the posterior. The output of a run is a
time-series of Blue's beliefs — ideally converging on the bias Red actually has.

## Repository layout

```
CogVuln/
├── cognitive-vulnerability/
│   └── cogvulnv.py        # The entire simulation: Attacker, Target, Defender,
│                          # CyberWorld, and the command-line driver
└── psychsim/              # Vendored snapshot of USC's PsychSim framework
    ├── psychsim/          # Framework source (world, agent, PWL representations, …)
    └── docs/              # Upstream Sphinx docs
```

## Installation

Requires Python 3.8+.

```bash
git clone https://github.com/sofiahirschmann/CogVuln.git
cd CogVuln
pip install -e ./psychsim
pip install -r requirements.txt
```

(`matplotlib` is only needed for `--plot`; the PsychSim core requires `numpy`, which
pip pulls in automatically.)

## Usage

The simulator runs in three modes, all from the repository root.

**1. Self-play** — let a (possibly biased) Red choose its own actions while Blue infers:

```bash
python cognitive-vulnerability/cogvulnv.py -n 1 -r 20 --baserate --plot
```

**2. Inference from a recorded sequence** — feed in an attacker's action trace and
watch Blue's posterior over biases update:

```bash
python cognitive-vulnerability/cogvulnv.py --observe cognitive-vulnerability/examples/seq_baserate.json
```

The sequence file is JSON (a list of `{"verb": ..., "target": ...}`) or CSV (`verb,target`
rows). Verbs accept either the short code (`PE`) or the full name (`PrivilegeEscalate`).

**3. Prediction** — after self-play or inference, forecast Red's next action as a
posterior-weighted mixture over the bias hypotheses:

```bash
python cognitive-vulnerability/cogvulnv.py --observe .../seq_baserate.json --predict 3
```

| Flag | Effect |
|------|--------|
| `-n, --number N`   | Number of target hosts (default 1) |
| `-r, --run N`      | Number of self-play steps (default 0 — build the world but don't run) |
| `--observe PATH`   | Infer over a recorded action sequence (`.json`/`.csv`); mutually exclusive with `-r` |
| `--predict [K]`    | Print the top-K predicted next actions (default K=5) |
| `--baserate`       | Give the true attacker base-rate neglect |
| `--lossaversion`   | Give the true attacker loss aversion |
| `--sunkcost`       | Give the true attacker sunk-cost bias |
| `--seed N`         | Random seed (default 54) |
| `-p, --plot`       | Plot Blue's beliefs about Red's biases over time |
| `-o, --output F`   | Write the belief time-series to a CSV file |
| `--save PATH`      | Serialize the PsychSim world to a file |
| `--profile`        | Profile the run with cProfile |
| `--debug LEVEL`    | Logging level (default WARNING) |

Each run finishes with the belief table: one row per observed step, one column per bias
hypothesis (`none`, `base_rate`, `loss_aversion`, `sunk_cost`), values summing to 1. In
self-play, a deadline "inject" is announced halfway through — the trigger a loss-averse
attacker reacts to. Example prediction output:

```
Predicted next action:
   34.0%  StealthServiceDiscovery on Target00
   33.8%  DiscoverRemoteSystems on Target00
   32.2%  AggressiveServiceDiscovery on Target00
```

### How the biases show up in behaviour

The biases are modelled so that each one changes *which action Red prefers*, which is
what lets Blue tell them apart from observed behaviour:

- **base-rate neglect** over-values aggressive actions (favours `AggressiveServiceDiscovery`);
- **loss aversion** rushes to lock in progress once a deadline is announced (favours the
  fastest-advancing / cash-out moves);
- **sunk cost** keeps working a host it has already invested effort in, rather than
  spreading across targets (only observable with `-n > 1`).

## License

MIT — see [LICENSE](cognitive-vulnerability/LICENSE). The vendored PsychSim framework
is also MIT licensed (© usc-psychsim); see [psychsim/LICENSE](psychsim/LICENSE).
