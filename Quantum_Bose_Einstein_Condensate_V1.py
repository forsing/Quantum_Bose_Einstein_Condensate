# Quantum_Bose_Einstein_Condensate 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
==================================================================
Quantum Bose Einstein Condensate V1
Penrose Onsager Density Matrix
Natural Orbitals
Two Mode Bose Hubbard Hamiltonian
Bosonic Interference
Exact Global MAP
==================================================================

Loto 7/39

Python 3.11.13
Qiskit 1.4.4
Apple Silicon M1
16 GB RAM

Lokalna simulacija kvantnog sistema.

Bez klasicnog ML regresora.
Bez klasifikatora.
Bez matrice tezina W.
Bez projekcije Statevector -> 7 x 39.
Bez slucajnog generisanja kombinacija.
Bez mesanja istorijskih redova.

Kvantna adaptacija Bose-Einstein kondenzata.

Dva moda sadrze ukupno sedam bozona.

Konacna projekcija zadrzava samo konfiguracije
sa sedam razlicitih brojeva.
"""


import random
import math
import itertools

from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import HamiltonianGate


random.seed(39)
np.random.seed(39)


# ================================================================
# CSV FAJLOVI
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# ================================================================
# GLOBALNA PODESAVANJA
# ================================================================

N = 39
K = 7

QUBITS = 3
DIM = 1 << QUBITS

MAX_RUN = 4

TOTAL_COMBINATIONS = math.comb(N, K)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

DETAILS = False
INTERNAL_CHECKS = True

EPS = 1.0e-14
ATOL = 1.0e-9

GRAM_BATCH = 256
MAP_BATCH = 256


# ================================================================
# PARAMETRI MATRICЕ GUSTINE
# ================================================================

@dataclass(frozen=True)
class DensityConfiguration:

    decay: float
    contrast: float


DENSITY_CONFIGURATIONS = (

    DensityConfiguration(
        decay=0.970,
        contrast=0.35,
    ),

    DensityConfiguration(
        decay=0.990,
        contrast=0.55,
    ),

    DensityConfiguration(
        decay=0.997,
        contrast=0.75,
    ),

    DensityConfiguration(
        decay=1.000,
        contrast=0.90,
    ),

)


# ================================================================
# PARAMETRI BOSE-HUBBARDOVOG HAMILTONIJANA
# ================================================================

@dataclass(frozen=True)
class HamiltonianParameters:

    tunneling: float
    interaction: float
    time: float


HAMILTONIAN_GRID = tuple(

    HamiltonianParameters(
        tunneling=tunneling,
        interaction=interaction,
        time=time,
    )

    for tunneling in (
        0.025,
        0.085,
        0.180,
    )

    for interaction in (
        -0.35,
        0.00,
        0.35,
    )

    for time in (
        0.35,
        0.80,
    )

)


# ================================================================
# FAKTORI NORMALIZACIJE FOCKOVIH STANJA
# ================================================================

"""
Za zauzece:

|7-r, r>

faktor bozonske normalizacije je:

sqrt((7-r)! * r!)

Koeficijenti polinoma prirodnih orbitala
mnoze se odgovarajucim faktorom.
"""

FOCK_FACTORS = np.asarray(

    [
        math.sqrt(
            math.factorial(K - r)
            * math.factorial(r)
        )

        for r in range(DIM)
    ],

    dtype=np.float64,

)


# ================================================================
# STRUKTURE PODATAKA
# ================================================================

@dataclass
class OrbitalHistory:

    first: np.ndarray
    second: np.ndarray
    fraction: np.ndarray
    eigenvalues: np.ndarray


@dataclass
class TransitionData:

    gram: np.ndarray
    observed: np.ndarray
    fraction: np.ndarray


@dataclass
class QuantumDistribution:

    first: np.ndarray
    second: np.ndarray
    amplitudes: np.ndarray
    coefficients: np.ndarray
    normalizer: float
    fraction: float


@dataclass
class Prediction:

    combination: tuple
    probability: float
    amplitude: complex
    checked: int
    total_mass: float


@dataclass
class Result:

    path: Path
    density_configuration: DensityConfiguration
    hamiltonian_parameters: HamiltonianParameters
    validation_nll: float
    test_nll: float
    prediction: Prediction
    distribution: QuantumDistribution
    history_size: int


# ================================================================
# POMOCNE FUNKCIJE
# ================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def normalize_vector(vector):

    vector = np.asarray(vector)

    norm = float(
        np.linalg.norm(vector)
    )

    require(
        np.isfinite(norm)
        and norm > EPS,
        "Neispravna norma vektora."
    )

    return vector / norm


def verify_unitary(operator):

    identity = np.eye(
        operator.shape[0],
        dtype=np.complex128,
    )

    require(
        np.allclose(
            operator.conj().T @ operator,
            identity,
            atol=ATOL,
            rtol=0.0,
        ),
        "Kvantni operator nije unitaran."
    )


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    values = sorted(
        int(number)
        for number in combination
    )

    if not values:
        return 0

    longest = 1
    current = 1

    for left, right in zip(
        values[:-1],
        values[1:],
    ):

        if right == left + 1:
            current += 1
        else:
            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(combination):

    require(
        len(combination) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(combination)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(combination) >= 1
        and max(combination) <= N,
        "NEXT je van opsega 1-39."
    )

    require(
        maximum_run(combination) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )


# ================================================================
# UCITAVANJE CSV
# ================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Nedostaje CSV: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = (
                line.replace(",", " ")
                .replace(";", " ")
                .replace("\t", " ")
                .replace('"', "")
            )

            tokens = line.split()

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem {K} brojeva."
                )

            try:

                numbers = tuple(
                    int(token)
                    for token in tokens
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj van opsega."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= 100,
        "Nedovoljno istorijskih kola."
    )

    return draws


# ================================================================
# PENROSE-ONSAGEROVA MATRICA GUSTINE
# ================================================================

"""
Svako istorijsko kolo predstavlja stanje
u prostoru sa 39 koordinata.

Za kombinaciju S:

x_i = 1 ako i pripada S
x_i = 0 u suprotnom

Priprema orbitalnog stanja:

a_i = 1 + contrast * (x_i - K/N)

psi = a / ||a||

Matrica gustine:

R_t = decay * R_(t-1) + |psi_t><psi_t|

rho_t = R_t / Tr(R_t)

Potpuna matrica ukljucuje dijagonalne
i vandijagonalne elemente.

Prirodne orbitale su sopstveni vektori rho_t.

Najveca sopstvena vrednost normalizovane
matrice daje modelsku kondenzatnu frakciju.

Ova matrica je konstrukcija iz istorijskih
podataka za nas prediktivni model.
"""


def encode_draw(
    draw,
    contrast,
):

    vector = np.full(
        N,
        1.0 - contrast * K / N,
        dtype=np.float64,
    )

    indices = (
        np.asarray(
            draw,
            dtype=np.int64,
        ) - 1
    )

    vector[indices] += contrast

    return normalize_vector(
        vector
    )


def deterministic_orthogonal(
    first,
):

    basis = np.arange(
        1,
        N + 1,
        dtype=np.float64,
    )

    candidate = (
        np.cos(
            basis * math.pi / N
        )
    )

    candidate -= (
        np.dot(
            candidate,
            first,
        )
        * first
    )

    if np.linalg.norm(candidate) <= EPS:

        candidate = np.zeros(
            N,
            dtype=np.float64,
        )

        candidate[
            np.argmin(
                np.abs(first)
            )
        ] = 1.0

        candidate -= (
            np.dot(
                candidate,
                first,
            )
            * first
        )

    return normalize_vector(
        candidate
    )


def orient_orbital(
    vector,
    reference,
):

    overlap = float(
        np.dot(
            vector,
            reference,
        )
    )

    if overlap < -EPS:

        return -vector

    if abs(overlap) <= EPS:

        index = int(
            np.argmax(
                np.abs(vector)
            )
        )

        if vector[index] < 0.0:
            return -vector

    return vector


class PenroseOnsagerMemory:

    def __init__(
        self,
        configuration,
    ):

        self.configuration = (
            configuration
        )

        self.rho = np.zeros(
            (N, N),
            dtype=np.float64,
        )

        self.trace = 0.0

        self.previous_second = None

    def update(self, draw):

        state = encode_draw(
            draw,
            self.configuration.contrast,
        )

        decay = (
            self.configuration.decay
        )

        self.rho *= decay

        self.rho += np.outer(
            state,
            state,
        )

        self.trace = (
            decay * self.trace
            + 1.0
        )

        density = (
            self.rho
            / self.trace
        )

        eigenvalues, eigenvectors = (
            np.linalg.eigh(
                density
            )
        )

        require(
            eigenvalues[0] >= -1.0e-9,
            "Matrica gustine nije pozitivna."
        )

        require(
            abs(
                float(
                    np.sum(eigenvalues)
                ) - 1.0
            ) < 1.0e-8,
            "Trag matrice gustine nije jedan."
        )

        first = eigenvectors[
            :,
            -1,
        ].copy()

        first = orient_orbital(
            first,
            state,
        )

        first = normalize_vector(
            first
        )

        second_value = max(
            float(eigenvalues[-2]),
            0.0,
        )

        if second_value <= 1.0e-12:

            second = (
                deterministic_orthogonal(
                    first
                )
            )

        else:

            second = eigenvectors[
                :,
                -2,
            ].copy()

            if self.previous_second is None:

                reference = state

            else:

                reference = (
                    self.previous_second
                )

            second = orient_orbital(
                second,
                reference,
            )

        second -= (
            np.dot(first, second)
            * first
        )

        second = normalize_vector(
            second
        )

        require(
            abs(
                np.dot(
                    first,
                    second,
                )
            ) < ATOL,
            "Prirodne orbitale nisu ortogonalne."
        )

        if second_value > 1.0e-12:

            self.previous_second = (
                second.copy()
            )

        fraction = float(
            np.clip(
                eigenvalues[-1],
                0.0,
                1.0,
            )
        )

        return (
            first,
            second,
            fraction,
            (
                float(eigenvalues[-1]),
                second_value,
            ),
        )

    def encode_history(
        self,
        draws,
    ):

        count = len(draws)

        first = np.empty(
            (count, N),
            dtype=np.float64,
        )

        second = np.empty(
            (count, N),
            dtype=np.float64,
        )

        fraction = np.empty(
            count,
            dtype=np.float64,
        )

        eigenvalues = np.empty(
            (count, 2),
            dtype=np.float64,
        )

        for index, draw in enumerate(
            draws
        ):

            (
                first[index],
                second[index],
                fraction[index],
                eigenvalues[index],
            ) = self.update(
                draw
            )

        return OrbitalHistory(
            first=first,
            second=second,
            fraction=fraction,
            eigenvalues=eigenvalues,
        )


# ================================================================
# BOSE-HUBBARDOV HAMILTONIJAN
# ================================================================

"""
Dva moda:

a i b

Ukupno sedam bozona.

Baza:

|7,0>
|6,1>
|5,2>
|4,3>
|3,4>
|2,5>
|1,6>
|0,7>

Tri kubita predstavljaju osam Fockovih stanja.

Hamiltonijan:

H = -J(a^dagger b + b^dagger a)

    + U/2 [
        n_a(n_a-1)
        + n_b(n_b-1)
      ]

J je intenzitet tunelovanja.

U je interakcija bozona.

Matricni element tunelovanja:

H[r,r+1] = -J sqrt((7-r)(r+1))
"""


def bose_hubbard_hamiltonian(
    parameters,
):

    hamiltonian = np.zeros(
        (DIM, DIM),
        dtype=np.float64,
    )

    tunneling = (
        parameters.tunneling
    )

    interaction = (
        parameters.interaction
    )

    for r in range(DIM):

        occupation_a = K - r
        occupation_b = r

        hamiltonian[r, r] = (
            0.5
            * interaction
            * (
                occupation_a
                * (occupation_a - 1)
                + occupation_b
                * (occupation_b - 1)
            )
        )

        if r < K:

            transition = (
                -tunneling
                * math.sqrt(
                    (K - r)
                    * (r + 1)
                )
            )

            hamiltonian[
                r,
                r + 1,
            ] = transition

            hamiltonian[
                r + 1,
                r,
            ] = transition

    require(
        np.allclose(
            hamiltonian,
            hamiltonian.T,
            atol=ATOL,
            rtol=0.0,
        ),
        "Bose-Hubbard Hamiltonijan nije hermitski."
    )

    return hamiltonian


# ================================================================
# QISKIT KVANTNA EVOLUCIJA
# ================================================================

@lru_cache(maxsize=None)
def build_quantum_circuit(
    parameters,
):

    hamiltonian = (
        bose_hubbard_hamiltonian(
            parameters
        )
    )

    circuit = QuantumCircuit(
        QUBITS,
        name="BoseEinsteinCondensate",
    )

    evolution = HamiltonianGate(
        hamiltonian,
        time=float(
            parameters.time
        ),
    )

    circuit.append(
        evolution,
        range(QUBITS),
    )

    return circuit


@lru_cache(maxsize=None)
def quantum_operator(
    parameters,
):

    circuit = (
        build_quantum_circuit(
            parameters
        )
    )

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    verify_unitary(
        operator
    )

    return operator


# ================================================================
# PRIPREMA KONDENZATA
# ================================================================

"""
Kondenzatna frakcija:

f = najveca sopstvena vrednost rho

Ulazni dvomodni spin-koherentni kondenzat:

c_r =
    sqrt(C(7,r))
    * f^((7-r)/2)
    * (1-f)^(r/2)

Vazi:

sum_r |c_r|^2 = 1

U ovoj adaptaciji preostala frakcija
se predstavlja drugim dominantnim modom.

To je dvomodno ogranicenje modela.

Kvantni propagator zatim stvara
kompleksne interferencione amplitude.
"""


def prepare_condensate_batch(
    fractions,
):

    fractions = np.asarray(
        fractions,
        dtype=np.float64,
    ).reshape(-1)

    fractions = np.clip(
        fractions,
        0.0,
        1.0,
    )

    amplitudes = np.empty(
        (len(fractions), DIM),
        dtype=np.complex128,
    )

    for r in range(DIM):

        amplitudes[:, r] = (
            math.sqrt(
                math.comb(K, r)
            )
            * np.power(
                fractions,
                0.5 * (K - r),
            )
            * np.power(
                1.0 - fractions,
                0.5 * r,
            )
        )

    norms = np.sum(
        np.abs(amplitudes) ** 2,
        axis=1,
    )

    require(
        np.allclose(
            norms,
            1.0,
            atol=ATOL,
            rtol=0.0,
        ),
        "Pocetni kondenzat nije normalizovan."
    )

    return amplitudes


def evolve_condensate_batch(
    fractions,
    parameters,
):

    initial = (
        prepare_condensate_batch(
            fractions
        )
    )

    operator = quantum_operator(
        parameters
    )

    evolved = (
        initial
        @ operator.T
    )

    # Kada postoji samo jedna prirodna orbitala,
    # drugi mod jos nema istorijsku informaciju.

    single_mode = (
        np.asarray(fractions)
        >= 1.0 - 1.0e-12
    )

    if np.any(single_mode):

        evolved[single_mode] = 0.0

        evolved[
            single_mode,
            0,
        ] = 1.0

    probabilities = (
        np.abs(evolved) ** 2
    )

    require(
        np.allclose(
            np.sum(
                probabilities,
                axis=1,
            ),
            1.0,
            atol=ATOL,
            rtol=0.0,
        ),
        "Evoluirani kondenzat nije normalizovan."
    )

    return evolved


def evolve_condensate_qiskit(
    fraction,
    parameters,
):

    initial = (
        prepare_condensate_batch(
            np.asarray(
                [fraction],
                dtype=np.float64,
            )
        )[0]
    )

    state = Statevector(
        initial
    )

    if fraction < 1.0 - 1.0e-12:

        circuit = (
            build_quantum_circuit(
                parameters
            )
        )

        state = state.evolve(
            circuit
        )

    else:

        single = np.zeros(
            DIM,
            dtype=np.complex128,
        )

        single[0] = 1.0

        state = Statevector(
            single
        )

    amplitudes = np.asarray(
        state.data,
        dtype=np.complex128,
    )

    reference = (
        evolve_condensate_batch(
            np.asarray([fraction]),
            parameters,
        )[0]
    )

    require(
        np.allclose(
            amplitudes,
            reference,
            atol=ATOL,
            rtol=0.0,
        ),
        "Qiskit NEXT i propagator nisu saglasni."
    )

    return amplitudes


# ================================================================
# BOZONSKA INTERFERENCIJA
# ================================================================

"""
Za kombinaciju S sa sedam razlicitih brojeva:

P_S(z) = product_{i in S} (u_i + z v_i)

u je prva prirodna orbitala.
v je druga prirodna orbitala.

Koeficijent kod z^r:

p_r(S) = [z^r] P_S(z)

Amplituda kombinacije:

A(S) =
    sum_r c_r
    * sqrt((7-r)! r!)
    * p_r(S)

c_r su kompleksne amplitude iz Qiskit kola.

Konacna raspodela:

P(S) = |A(S)|^2 / Z

Interferencija se racuna pre kvadriranja.

Razliciti modovi mogu pojacati ili potisnuti
amplitudu cele sedmorke.
"""


def observed_polynomials(
    first,
    second,
    draws,
):

    rows = len(draws)

    indices = draws - 1

    row_indices = np.arange(
        rows
    )[:, None]

    selected_first = first[
        row_indices,
        indices,
    ]

    selected_second = second[
        row_indices,
        indices,
    ]

    coefficients = np.zeros(
        (rows, DIM),
        dtype=np.float64,
    )

    coefficients[:, 0] = 1.0

    for position in range(K):

        previous = coefficients.copy()

        coefficients.fill(0.0)

        coefficients += (
            previous
            * selected_first[
                :,
                position:position + 1,
            ]
        )

        coefficients[:, 1:] += (
            previous[:, :-1]
            * selected_second[
                :,
                position:position + 1,
            ]
        )

    return coefficients


def combination_polynomial(
    first,
    second,
    combination,
):

    polynomial = np.zeros(
        DIM,
        dtype=np.float64,
    )

    polynomial[0] = 1.0

    for number in combination:

        index = int(number) - 1

        previous = (
            polynomial.copy()
        )

        polynomial = (
            first[index]
            * previous
        )

        polynomial[1:] += (
            second[index]
            * previous[:-1]
        )

    return polynomial


# ================================================================
# EGZAKTNA NORMALIZACIJA PREKO GRAMOVE MATRICE
# ================================================================

"""
Za svaku sedmorku imamo polinomski vektor p(S).

Gramova matrica:

G = sum_S p(S) p(S)^T

Ako je:

d_r = c_r sqrt((7-r)! r!)

onda:

Z = d^dagger G d

Gramovu matricu gradimo bez eksplicitne
enumeracije svih kombinacija tokom treninga.

Za novi broj i:

p_new = u_i p_old + v_i Shift(p_old)

Za Gramovu matricu:

G_new =
    u_i^2 G
    + u_i v_i (Shift G + G Shift^T)
    + v_i^2 Shift G Shift^T

Azuriranje ide od veceg ka manjem broju
izabranih elemenata.

Zato se isti broj ne moze koristiti dvaput.
"""


def gram_batch(
    first,
    second,
    count=K,
):

    first = np.asarray(
        first,
        dtype=np.float64,
    )

    second = np.asarray(
        second,
        dtype=np.float64,
    )

    require(
        first.shape == second.shape,
        "Gramova matrica: neispravne orbitale."
    )

    rows, positions = first.shape

    matrices = [

        np.zeros(
            (
                rows,
                degree + 1,
                degree + 1,
            ),
            dtype=np.float64,
        )

        for degree in range(count + 1)
    ]

    matrices[0][:, 0, 0] = 1.0

    for index in range(positions):

        u = first[
            :,
            index,
        ][:, None, None]

        v = second[
            :,
            index,
        ][:, None, None]

        uu = u * u
        uv = u * v
        vv = v * v

        limit = min(
            count,
            index + 1,
        )

        for degree in range(
            limit,
            0,
            -1,
        ):

            previous = matrices[
                degree - 1
            ]

            current = matrices[
                degree
            ]

            current[
                :,
                :-1,
                :-1,
            ] += (
                uu * previous
            )

            current[
                :,
                1:,
                :-1,
            ] += (
                uv * previous
            )

            current[
                :,
                :-1,
                1:,
            ] += (
                uv * previous
            )

            current[
                :,
                1:,
                1:,
            ] += (
                vv * previous
            )

    return matrices[count]


def build_gram_history(
    first,
    second,
):

    count = len(first)

    output = np.empty(
        (count, DIM, DIM),
        dtype=np.float64,
    )

    for start in range(
        0,
        count,
        GRAM_BATCH,
    ):

        end = min(
            start + GRAM_BATCH,
            count,
        )

        output[
            start:end
        ] = gram_batch(
            first[start:end],
            second[start:end],
        )

    require(
        np.all(
            np.isfinite(output)
        ),
        "Gramova matrica sadrzi neispravne vrednosti."
    )

    return output


def normalization_batch(
    gram,
    coefficients,
):

    values = np.einsum(
        "bi,bij,bj->b",
        coefficients.conj(),
        gram,
        coefficients,
        optimize=True,
    )

    require(
        np.max(
            np.abs(values.imag)
        ) < 1.0e-8,
        "Normalizacija ima imaginarni deo."
    )

    values = values.real

    require(
        np.all(np.isfinite(values))
        and np.all(values > EPS),
        "Neispravna bozonska normalizacija."
    )

    require(
        np.max(values) <= 1.0 + 1.0e-7,
        "Masa projekcije je veca od jedan."
    )

    return values


# ================================================================
# HRONOLOSKI PRELAZI
# ================================================================

def make_transitions(
    history,
    draws,
):

    first = history.first[:-1]
    second = history.second[:-1]

    targets = draws[1:]

    require(
        len(first) == len(targets),
        "Neispravni istorijski prelazi."
    )

    observed = observed_polynomials(
        first,
        second,
        targets,
    )

    gram = build_gram_history(
        first,
        second,
    )

    return TransitionData(
        gram=gram,
        observed=observed,
        fraction=history.fraction[:-1],
    )


# ================================================================
# NEGATIVE LOG LIKELIHOOD
# ================================================================

def evaluate_nll(
    transitions,
    parameters,
    start,
    end,
):

    require(
        0 <= start < end
        <= len(transitions.fraction),
        "Neispravan interval za NLL."
    )

    fractions = (
        transitions.fraction[
            start:end
        ]
    )

    amplitudes = (
        evolve_condensate_batch(
            fractions,
            parameters,
        )
    )

    coefficients = (
        amplitudes
        * FOCK_FACTORS[None, :]
    )

    observed = (
        transitions.observed[
            start:end
        ]
    )

    observed_amplitudes = np.einsum(
        "bi,bi->b",
        observed,
        coefficients,
        optimize=False,
    )

    scores = (
        np.abs(
            observed_amplitudes
        ) ** 2
    )

    if np.any(scores <= 0.0):
        return math.inf

    normalizers = (
        normalization_batch(
            transitions.gram[
                start:end
            ],
            coefficients,
        )
    )

    require(
        np.all(
            scores
            <= normalizers + 1.0e-10
        ),
        "Verovatnoca kombinacije je veca od jedan."
    )

    losses = (
        np.log(normalizers)
        - np.log(scores)
    )

    require(
        np.all(
            np.isfinite(losses)
        ),
        "NLL nije konacan."
    )

    return float(
        np.mean(losses)
    )


# ================================================================
# UCENJE BOSE-HUBBARDOVOG HAMILTONIJANA
# ================================================================

"""
Parametri koji se uce:

J   - tunelovanje
U   - bozonska interakcija
tau - vreme evolucije

Kriterijum:

minimalni prosecni negativni logaritam
verovatnoce stvarnih istorijskih sedmorki.

Svi kandidati koriste Qiskit HamiltonianGate.

Ne koristi se klasican ML prediktor.
"""


def fit_hamiltonian(
    transitions,
    end,
):

    best_parameters = None
    best_nll = math.inf

    for parameters in HAMILTONIAN_GRID:

        nll = evaluate_nll(
            transitions,
            parameters,
            0,
            end,
        )

        if nll < best_nll:

            best_nll = nll

            best_parameters = (
                parameters
            )

    require(
        best_parameters is not None,
        "Ucenje Hamiltonijana nije uspelo."
    )

    return (
        best_parameters,
        best_nll,
    )


# ================================================================
# HRONOLOSKA PODELA
# ================================================================

def chronological_split(
    transition_count,
):

    train_end = int(
        transition_count
        * TRAIN_RATIO
    )

    validation_end = int(
        transition_count
        * (
            TRAIN_RATIO
            + VALID_RATIO
        )
    )

    require(
        0 < train_end
        < validation_end
        < transition_count,
        "Neispravna hronoloska podela."
    )

    return (
        train_end,
        validation_end,
    )


# ================================================================
# VALIDACIJA MATRICE GUSTINE
# ================================================================

def select_density_configuration(
    draws,
    train_end,
    validation_end,
):

    available_draws = draws[
        :validation_end + 1
    ]

    best_configuration = None
    best_validation = math.inf

    for configuration in DENSITY_CONFIGURATIONS:

        memory = PenroseOnsagerMemory(
            configuration
        )

        history = memory.encode_history(
            available_draws
        )

        transitions = make_transitions(
            history,
            available_draws,
        )

        parameters, training_nll = (
            fit_hamiltonian(
                transitions,
                train_end,
            )
        )

        validation_nll = evaluate_nll(
            transitions,
            parameters,
            train_end,
            validation_end,
        )

        if DETAILS:

            print(
                f"DECAY {configuration.decay:.3f} | "
                f"CONTRAST {configuration.contrast:.2f} | "
                f"TRAIN {training_nll:.8f} | "
                f"VAL {validation_nll:.8f}"
            )

        if validation_nll < best_validation:

            best_validation = (
                validation_nll
            )

            best_configuration = (
                configuration
            )

        del transitions
        del history

    require(
        best_configuration is not None,
        "Nema validne konfiguracije matrice gustine."
    )

    return (
        best_configuration,
        best_validation,
    )


# ================================================================
# KONACNA KVANTNA RASPODELA
# ================================================================

def build_next_distribution(
    history,
    parameters,
):

    first = history.first[-1].copy()

    second = history.second[-1].copy()

    fraction = float(
        history.fraction[-1]
    )

    # Direktna Qiskit NEXT evolucija.

    amplitudes = (
        evolve_condensate_qiskit(
            fraction,
            parameters,
        )
    )

    coefficients = (
        amplitudes
        * FOCK_FACTORS
    )

    gram = gram_batch(
        first[None, :],
        second[None, :],
    )

    normalizer = float(
        normalization_batch(
            gram,
            coefficients[None, :],
        )[0]
    )

    return QuantumDistribution(
        first=first,
        second=second,
        amplitudes=amplitudes,
        coefficients=coefficients,
        normalizer=normalizer,
        fraction=fraction,
    )


def combination_amplitude(
    distribution,
    combination,
):

    polynomial = (
        combination_polynomial(
            distribution.first,
            distribution.second,
            combination,
        )
    )

    return complex(
        np.dot(
            polynomial,
            distribution.coefficients,
        )
    )


def combination_probability(
    distribution,
    combination,
):

    amplitude = (
        combination_amplitude(
            distribution,
            combination,
        )
    )

    return float(
        abs(amplitude) ** 2
        / distribution.normalizer
    )


# ================================================================
# EGZAKTNI GLOBALNI MAP
# ================================================================

"""
Svaka sortirana sedmorka ima jedinstven oblik:

a < b < c < pivot < d < e < f

Leva trojka:
L(z)

Srednji broj:
M(z)

Desna trojka:
R(z)

P_S(z) = L(z) M(z) R(z)

Za svaki pivot racunamo matricu:

B[i,j] =
    u_pivot * d[i+j]
    + v_pivot * d[i+j+1]

Amplituda:

A(S) = L^T B R

Tako se sve kombinacije racunaju u blokovima.

Nema potrebe za cuvanjem svih 15.380.937
kombinacija u RAM memoriji.

Istovremeno se proverava ukupna masa
dobijena nezavisnom Gramovom normalizacijom.
"""


@lru_cache(maxsize=None)
def triples_between(
    start,
    stop,
):

    triples = np.asarray(
        list(
            itertools.combinations(
                range(start, stop),
                3,
            )
        ),
        dtype=np.int16,
    )

    return triples.reshape(
        -1,
        3,
    )


def triple_polynomials(
    first,
    second,
    triples,
):

    a = triples[:, 0]
    b = triples[:, 1]
    c = triples[:, 2]

    ua = first[a]
    ub = first[b]
    uc = first[c]

    va = second[a]
    vb = second[b]
    vc = second[c]

    output = np.empty(
        (len(triples), 4),
        dtype=np.float64,
    )

    output[:, 0] = (
        ua * ub * uc
    )

    output[:, 1] = (
        va * ub * uc
        + ua * vb * uc
        + ua * ub * vc
    )

    output[:, 2] = (
        va * vb * uc
        + va * ub * vc
        + ua * vb * vc
    )

    output[:, 3] = (
        va * vb * vc
    )

    return output


def pivot_interference_matrix(
    first,
    second,
    coefficients,
    pivot,
):

    indices = np.add.outer(
        np.arange(4),
        np.arange(4),
    )

    matrix = (
        first[pivot]
        * coefficients[indices]
        + second[pivot]
        * coefficients[indices + 1]
    )

    return matrix


# ================================================================
# DOZVOLJENA DUZINA UZASTOPNOG NIZA
# ================================================================

"""
Svaka strana ima samo tri broja.

Niz duzi od cetiri mora ukljucivati pivot.

Za levu trojku racunamo broj uzastopnih
elemenata neposredno pre pivota.

Za desnu trojku racunamo broj uzastopnih
elemenata neposredno posle pivota.

Uslov:

left_run + 1 + right_run <= 4

Ogranicenje se primenjuje u samom trazenju MAP.

Normalizacija i dalje obuhvata sva istorijski
moguca kola.
"""


def left_boundary_runs(
    triples,
    pivot,
):

    first = (
        triples[:, 2]
        == pivot - 1
    )

    second = (
        first
        & (
            triples[:, 1]
            == pivot - 2
        )
    )

    third = (
        second
        & (
            triples[:, 0]
            == pivot - 3
        )
    )

    return (
        first.astype(np.int8)
        + second.astype(np.int8)
        + third.astype(np.int8)
    )


def right_boundary_runs(
    triples,
    pivot,
):

    first = (
        triples[:, 0]
        == pivot + 1
    )

    second = (
        first
        & (
            triples[:, 1]
            == pivot + 2
        )
    )

    third = (
        second
        & (
            triples[:, 2]
            == pivot + 3
        )
    )

    return (
        first.astype(np.int8)
        + second.astype(np.int8)
        + third.astype(np.int8)
    )


# ================================================================
# BLOKOVSKA EGZAKTNA PRETRAGA
# ================================================================

def exact_global_map(
    distribution,
):

    first = distribution.first
    second = distribution.second

    coefficients = (
        distribution.coefficients
    )

    position_count = len(first)

    expected_count = math.comb(
        position_count,
        K,
    )

    best_score = -math.inf
    best_combination = None
    best_amplitude = None

    checked = 0
    total_mass = 0.0

    for pivot in range(
        3,
        position_count - 3,
    ):

        left = triples_between(
            0,
            pivot,
        )

        right = triples_between(
            pivot + 1,
            position_count,
        )

        if len(left) == 0:
            continue

        if len(right) == 0:
            continue

        left_polynomials = (
            triple_polynomials(
                first,
                second,
                left,
            )
        )

        right_polynomials = (
            triple_polynomials(
                first,
                second,
                right,
            )
        )

        interference = (
            pivot_interference_matrix(
                first,
                second,
                coefficients,
                pivot,
            )
        )

        left_runs = left_boundary_runs(
            left,
            pivot,
        )

        right_runs = right_boundary_runs(
            right,
            pivot,
        )

        right_transposed = (
            np.ascontiguousarray(
                right_polynomials.T
            )
        )

        checked += (
            len(left)
            * len(right)
        )

        for start in range(
            0,
            len(left),
            MAP_BATCH,
        ):

            end = min(
                start + MAP_BATCH,
                len(left),
            )

            left_batch = (
                left_polynomials[
                    start:end
                ]
            )

            # A(S) = L^T B R.
            # Razdvojeni realni i imaginarni delovi.

            real_part = (
                left_batch
                @ interference.real
            ) @ right_transposed

            imaginary_part = (
                left_batch
                @ interference.imag
            ) @ right_transposed

            scores = (
                real_part * real_part
                + imaginary_part * imaginary_part
            )

            # Potpuna masa svih sedmorki.

            total_mass += float(
                np.sum(
                    scores,
                    dtype=np.float64,
                )
            )

            # Dozvoljeni NEXT prostor.

            invalid = (
                left_runs[
                    start:end,
                    None,
                ]
                + 1
                + right_runs[None, :]
                > MAX_RUN
            )

            scores[invalid] = -np.inf

            flat_index = int(
                np.argmax(scores)
            )

            row, column = (
                np.unravel_index(
                    flat_index,
                    scores.shape,
                )
            )

            score = float(
                scores[row, column]
            )

            if not np.isfinite(score):
                continue

            if score < best_score:
                continue

            selected_left = (
                left[start + row]
            )

            selected_right = (
                right[column]
            )

            combination = (
                tuple(
                    int(value) + 1
                    for value in selected_left
                )
                + (pivot + 1,)
                + tuple(
                    int(value) + 1
                    for value in selected_right
                )
            )

            if (
                score > best_score
                or (
                    score == best_score
                    and (
                        best_combination is None
                        or combination < best_combination
                    )
                )
            ):

                best_score = score

                best_combination = (
                    combination
                )

                best_amplitude = complex(
                    real_part[row, column],
                    imaginary_part[row, column],
                )

    require(
        checked == expected_count,
        "Nisu pregledane sve kombinacije."
    )

    require(
        best_combination is not None,
        "Globalni MAP nema resenje."
    )

    require(
        math.isclose(
            total_mass,
            distribution.normalizer,
            rel_tol=1.0e-8,
            abs_tol=1.0e-12,
        ),
        "Enumeracija i Gramova normalizacija nisu saglasne."
    )

    direct_amplitude = (
        combination_amplitude(
            distribution,
            best_combination,
        )
    )

    require(
        np.isclose(
            direct_amplitude,
            best_amplitude,
            atol=1.0e-11,
            rtol=1.0e-8,
        ),
        "Direktna i blokovska amplituda nisu saglasne."
    )

    probability = float(
        best_score
        / distribution.normalizer
    )

    require(
        probability > 0.0
        and probability <= 1.0 + ATOL,
        "Neispravna NEXT verovatnoca."
    )

    require(
        maximum_run(best_combination)
        <= MAX_RUN,
        "Nedozvoljen uzastopni niz."
    )

    if position_count == N:

        verify_combination(
            best_combination
        )

    return Prediction(
        combination=best_combination,
        probability=probability,
        amplitude=best_amplitude,
        checked=checked,
        total_mass=total_mass,
    )


# ================================================================
# INTERNA PROVERA MATRICE GUSTINE
# ================================================================

def check_density_matrix():

    draws = np.asarray(
        [
            [1, 5, 9, 13, 18, 27, 39],
            [2, 6, 10, 14, 21, 28, 38],
            [3, 7, 11, 15, 22, 29, 37],
            [4, 8, 12, 16, 23, 30, 36],
            [5, 9, 13, 17, 24, 31, 35],
        ],
        dtype=np.int64,
    )

    for configuration in DENSITY_CONFIGURATIONS:

        memory = (
            PenroseOnsagerMemory(
                configuration
            )
        )

        history = memory.encode_history(
            draws
        )

        require(
            np.allclose(
                np.sum(
                    history.first ** 2,
                    axis=1,
                ),
                1.0,
                atol=ATOL,
                rtol=0.0,
            ),
            "Prve orbitale nisu normalizovane."
        )

        require(
            np.allclose(
                np.sum(
                    history.second ** 2,
                    axis=1,
                ),
                1.0,
                atol=ATOL,
                rtol=0.0,
            ),
            "Druge orbitale nisu normalizovane."
        )

        overlap = np.sum(
            history.first
            * history.second,
            axis=1,
        )

        require(
            np.max(
                np.abs(overlap)
            ) < ATOL,
            "Prirodne orbitale nisu ortogonalne."
        )

        require(
            np.all(
                history.fraction >= 0.0
            )
            and np.all(
                history.fraction <= 1.0
            ),
            "Neispravna kondenzatna frakcija."
        )


# ================================================================
# INTERNA PROVERA QISKIT EVOLUCIJE
# ================================================================

def check_quantum_evolution():

    fractions = np.asarray(
        [
            0.0,
            0.20,
            0.50,
            0.85,
            1.0,
        ],
        dtype=np.float64,
    )

    for parameters in HAMILTONIAN_GRID:

        operator = quantum_operator(
            parameters
        )

        verify_unitary(operator)

        batch = (
            evolve_condensate_batch(
                fractions,
                parameters,
            )
        )

        for index, fraction in enumerate(
            fractions
        ):

            direct = (
                evolve_condensate_qiskit(
                    float(fraction),
                    parameters,
                )
            )

            require(
                np.allclose(
                    direct,
                    batch[index],
                    atol=ATOL,
                    rtol=0.0,
                ),
                "Qiskit batch i direktna evolucija se razlikuju."
            )


# ================================================================
# INTERNA PROVERA BOZONSKE NORMALIZACIJE
# ================================================================

def check_bosonic_normalization():

    small_n = 12

    coordinates = np.arange(
        1,
        small_n + 1,
        dtype=np.float64,
    )

    first = normalize_vector(
        1.0
        + 0.15
        * np.sin(
            coordinates * 0.73
        )
    )

    second = np.cos(
        coordinates * 0.91
    )

    second -= (
        np.dot(first, second)
        * first
    )

    second = normalize_vector(
        second
    )

    gram = gram_batch(
        first[None, :],
        second[None, :],
    )[0]

    brute_gram = np.zeros(
        (DIM, DIM),
        dtype=np.float64,
    )

    for combination in itertools.combinations(
        range(1, small_n + 1),
        K,
    ):

        polynomial = (
            combination_polynomial(
                first,
                second,
                combination,
            )
        )

        brute_gram += np.outer(
            polynomial,
            polynomial,
        )

    require(
        np.allclose(
            gram,
            brute_gram,
            atol=1.0e-12,
            rtol=1.0e-8,
        ),
        "Gramova matrica nije jednaka potpunoj enumeraciji."
    )

    parameters = (
        HAMILTONIAN_GRID[4]
    )

    amplitudes = (
        evolve_condensate_qiskit(
            0.78,
            parameters,
        )
    )

    coefficients = (
        amplitudes
        * FOCK_FACTORS
    )

    normalizer = float(
        normalization_batch(
            gram[None, :, :],
            coefficients[None, :],
        )[0]
    )

    distribution = QuantumDistribution(
        first=first,
        second=second,
        amplitudes=amplitudes,
        coefficients=coefficients,
        normalizer=normalizer,
        fraction=0.78,
    )

    total_probability = 0.0
    brute_maximum = -math.inf

    for combination in itertools.combinations(
        range(1, small_n + 1),
        K,
    ):

        probability = (
            combination_probability(
                distribution,
                combination,
            )
        )

        total_probability += (
            probability
        )

        if (
            maximum_run(combination)
            <= MAX_RUN
        ):

            brute_maximum = max(
                brute_maximum,
                probability,
            )

    require(
        abs(
            total_probability - 1.0
        ) < 1.0e-8,
        "Zbir bozonskih verovatnoca nije jedan."
    )

    prediction = exact_global_map(
        distribution
    )

    require(
        math.isclose(
            prediction.probability,
            brute_maximum,
            rel_tol=1.0e-8,
            abs_tol=1.0e-12,
        ),
        "Globalni MAP nije saglasan sa potpunom pretragom."
    )


# ================================================================
# INTERNA PROVERA JEDNOG MODA
# ================================================================

def check_single_mode():

    first = normalize_vector(
        np.ones(
            N,
            dtype=np.float64,
        )
    )

    second = deterministic_orthogonal(
        first
    )

    amplitudes = np.zeros(
        DIM,
        dtype=np.complex128,
    )

    amplitudes[0] = 1.0

    coefficients = (
        amplitudes
        * FOCK_FACTORS
    )

    gram = gram_batch(
        first[None, :],
        second[None, :],
    )

    normalizer = float(
        normalization_batch(
            gram,
            coefficients[None, :],
        )[0]
    )

    expected = (
        math.factorial(K)
        * math.comb(N, K)
        / (N ** K)
    )

    require(
        math.isclose(
            normalizer,
            expected,
            rel_tol=1.0e-9,
            abs_tol=1.0e-12,
        ),
        "Jednomodni granicni slucaj nije ispravan."
    )


# ================================================================
# INTERNA PROVERA HRONOLOGIJE
# ================================================================

def check_chronology():

    draws = np.asarray(
        [
            [1, 5, 9, 14, 21, 26, 39],
            [2, 6, 10, 15, 22, 27, 38],
            [3, 7, 11, 16, 23, 28, 37],
            [4, 8, 12, 17, 24, 29, 36],
            [5, 9, 13, 18, 25, 30, 35],
        ],
        dtype=np.int64,
    )

    configuration = (
        DENSITY_CONFIGURATIONS[0]
    )

    complete = PenroseOnsagerMemory(
        configuration
    ).encode_history(
        draws
    )

    for end in range(
        1,
        len(draws) + 1,
    ):

        prefix = PenroseOnsagerMemory(
            configuration
        ).encode_history(
            draws[:end]
        )

        require(
            np.allclose(
                prefix.first,
                complete.first[:end],
                atol=ATOL,
                rtol=0.0,
            ),
            "Buduca kola menjaju prvu orbitalu."
        )

        require(
            np.allclose(
                prefix.second,
                complete.second[:end],
                atol=ATOL,
                rtol=0.0,
            ),
            "Buduca kola menjaju drugu orbitalu."
        )

        require(
            np.allclose(
                prefix.fraction,
                complete.fraction[:end],
                atol=ATOL,
                rtol=0.0,
            ),
            "Buduca kola menjaju kondenzatnu frakciju."
        )


# ================================================================
# INTERNE PROVERE
# ================================================================

def run_internal_checks():

    check_density_matrix()

    check_quantum_evolution()

    check_bosonic_normalization()

    check_single_mode()

    check_chronology()

    if DETAILS:

        print(
            "INTERNE PROVERE | OK"
        )


# ================================================================
# OBRADA JEDNOG CSV FAJLA
# ================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    transition_count = (
        len(draws) - 1
    )

    train_end, validation_end = (
        chronological_split(
            transition_count
        )
    )

    # ------------------------------------------------------------
    # 1. Hronoloska validacija matrice gustine.
    # ------------------------------------------------------------

    configuration, validation_nll = (
        select_density_configuration(
            draws,
            train_end,
            validation_end,
        )
    )

    # ------------------------------------------------------------
    # 2. Prirodne orbitale kompletne istorije.
    # ------------------------------------------------------------

    memory = PenroseOnsagerMemory(
        configuration
    )

    history = memory.encode_history(
        draws
    )

    transitions = make_transitions(
        history,
        draws,
    )

    require(
        len(transitions.fraction)
        == transition_count,
        "Nisu obradjeni svi istorijski prelazi."
    )

    # ------------------------------------------------------------
    # 3. Ucenje pre nezavisnog testa.
    # ------------------------------------------------------------

    test_parameters, _ = (
        fit_hamiltonian(
            transitions,
            validation_end,
        )
    )

    # ------------------------------------------------------------
    # 4. Nezavisan hronoloski test.
    # ------------------------------------------------------------

    test_nll = evaluate_nll(
        transitions,
        test_parameters,
        validation_end,
        transition_count,
    )

    # ------------------------------------------------------------
    # 5. Zavrsno ucenje na svim prelazima.
    # ------------------------------------------------------------

    final_parameters, final_nll = (
        fit_hamiltonian(
            transitions,
            transition_count,
        )
    )

    # ------------------------------------------------------------
    # 6. Direktna Qiskit NEXT predikcija.
    # ------------------------------------------------------------

    distribution = (
        build_next_distribution(
            history,
            final_parameters,
        )
    )

    # ------------------------------------------------------------
    # 7. Egzaktna pretraga svih kombinacija.
    # ------------------------------------------------------------

    prediction = exact_global_map(
        distribution
    )

    require(
        prediction.checked
        == TOTAL_COMBINATIONS,
        "Nepotpuna globalna pretraga."
    )

    if DETAILS:

        print(
            f"ISTORIJA    | {len(draws)}"
        )

        print(
            f"PRELAZI     | {transition_count}"
        )

        print(
            f"DECAY       | {configuration.decay:.4f}"
        )

        print(
            f"CONTRAST    | {configuration.contrast:.4f}"
        )

        print(
            f"CONDENSATE  | {distribution.fraction:.10f}"
        )

        print(
            f"ORBITAL 1   | {history.eigenvalues[-1, 0]:.10f}"
        )

        print(
            f"ORBITAL 2   | {history.eigenvalues[-1, 1]:.10f}"
        )

        print(
            f"TUNNELING   | {final_parameters.tunneling:.6f}"
        )

        print(
            f"INTERACTION | {final_parameters.interaction:.6f}"
        )

        print(
            f"TIME        | {final_parameters.time:.6f}"
        )

        print(
            f"FINAL NLL   | {final_nll:.8f}"
        )

        print(
            f"GRAM MASS   | {distribution.normalizer:.12f}"
        )

        print(
            f"ENUM MASS   | {prediction.total_mass:.12f}"
        )

        print(
            f"COMBINATIONS | {prediction.checked}"
        )

        print(
            f"P(NEXT)     | {prediction.probability:.12e}"
        )

    return Result(
        path=path,
        density_configuration=configuration,
        hamiltonian_parameters=final_parameters,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        distribution=distribution,
        history_size=len(draws),
    )


# ================================================================
# PROVERA ISTIH NEXT REZULTATA
# ================================================================

def check_identical_predictions(results):

    for first, second in itertools.combinations(
        results,
        2,
    ):

        if (
            first.prediction.combination
            != second.prediction.combination
        ):

            continue

        distribution_a = (
            first.distribution
        )

        distribution_b = (
            second.distribution
        )

        orbital_overlap = float(
            abs(
                np.dot(
                    distribution_a.first,
                    distribution_b.first,
                )
            ) ** 2
        )

        quantum_fidelity = float(
            abs(
                np.vdot(
                    distribution_a.amplitudes,
                    distribution_b.amplitudes,
                )
            ) ** 2
        )

        same_first = np.allclose(
            distribution_a.first,
            distribution_b.first,
            atol=1.0e-10,
            rtol=0.0,
        )

        same_second = np.allclose(
            distribution_a.second,
            distribution_b.second,
            atol=1.0e-10,
            rtol=0.0,
        )

        same_amplitudes = (
            abs(
                quantum_fidelity - 1.0
            ) < 1.0e-10
        )

        print()

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(
            first.path.name
        )

        print(
            second.path.name
        )

        if (
            same_first
            and same_second
            and same_amplitudes
        ):

            print(
                "UPOZORENJE | Jednake orbitale i kvantna stanja."
            )

            print(
                "Proveriti ulaze i mogucu degeneraciju."
            )

        else:

            print(
                "Razlicite reprezentacije daju isti MAP."
            )

        print(
            f"ORBITAL OVERLAP | "
            f"{min(1.0, orbital_overlap):.10f}"
        )

        print(
            f"FOCK FIDELITY   | "
            f"{min(1.0, quantum_fidelity):.10f}"
        )


# ================================================================
# ISPIS
# ================================================================

def print_header():

    print("=" * 66)

    print(
        "Quantum Bose Einstein Condensate V1"
    )

    print(
        "Penrose Onsager | Natural Orbitals"
    )

    print(
        "Qiskit Bose Hubbard | Bosonic Interference"
    )

    print(
        "15.380.937 Combinations | Exact Global MAP"
    )

    print("=" * 66)


def print_result(result):

    print()

    print(
        result.path.name
    )

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | "
        f"{format_combination(result.prediction.combination)}"
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if INTERNAL_CHECKS:

        run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_identical_predictions(
        results
    )

    print()

    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Bose Einstein Condensate V1
Penrose Onsager | Natural Orbitals
Qiskit Bose Hubbard | Bosonic Interference
15.380.937 Combinations | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.55325669
TEST       | NLL 16.55621468
NEXT       | 01 06 07 11 13 23 32

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.55772418
TEST       | NLL 16.55477411
NEXT       | 06 07 19 23 30 37 38

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.56082633
TEST       | NLL 16.54758744
NEXT       | 01 04 11 18 20 25 28

==================================================================
"""



"""
Kolektivno kvantno ponašanje i izdvajanje dominantnih modova pomoću Penrose-Onsagerovog kriterijuma. 

Za NEXT:
- Quantum Density Matrix — kolektivno stanje istorijskih kola.
- Natural Orbitals — izdvajanje dominantnih kvantnih modova.
- Condensate Fraction — merenje koncentracije stanja.
- Bosonic Interference — zajedničke amplitude sedam brojeva.
- Hard-core ograničenje — najviše jedno zauzeće po broju.
Qiskit direktno učestvuje u predikciji.

Raspodela koja uključuje interferenciju dva moda i isključuje duplikate.


- Penrose-Onsagerova matrica gustine.
- Dve dominantne prirodne orbitale.
- Bose-Hubbardov Hamiltonijan.
- Qiskit sa 3 kubita za osam stanja zauzeća dva moda.
- Bozonska interferencija amplituda svih sedam brojeva.
- Egzaktna pretraga svih 15.380.937 kombinacija.

Bez klasičnog ML prediktora. 
Klasična numerika služi za spektralnu analizu, izbor parametara i dekodiranje kvantnih amplituda. 


Svih osam kompleksnih Qiskit amplituda učestvuje u zajedničkoj amplitudi sedmorke. 
Program nezavisno proverava normalizaciju preko Gramove matrice i kompletne enumeracije.

Detaljna dijagnostika je isključena. 
"""
