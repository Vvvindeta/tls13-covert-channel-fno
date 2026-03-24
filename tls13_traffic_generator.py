"""
# Чистый трафик
python tls13_traffic_generator.py --mode clean --sessions 5 --seed 42

# Тайминговый скрытый канал (формула 3.1)
python tls13_traffic_generator.py --mode timing --delta 0.27 --p-inject 0.2

# Длиновый скрытый канал (формула 3.12)
python tls13_traffic_generator.py --mode length --gamma 15 --p-inject 0.2

╔══════════════════════════════════════════════════════════════════════════════╗
║  ГЕНЕРАТОР СИНТЕТИЧЕСКОГО ИНТЕРНЕТ-ТРАФИКА TLS 1.3                           ║
║  C ПОДДЕРЖКОЙ ИНЪЕКЦИИ СКРЫТЫХ КАНАЛОВ                                       ║
║                                                                              ║
║  Реализация математической модели из дипломной работы.                       ║
║  Каждый блок снабжён ссылками на формулы оригинального документа.            ║
╚══════════════════════════════════════════════════════════════════════════════╝

Структура модуля:
  Блок 0  — Импорт и константы
  Блок 1  — Параметры распределений (все формулы из разделов 2-3)
  Блок 2  — Конечный автомат TLS 1.3 (формула 2.1, таблица 1)
  Блок 3  — Генераторы длин пакетов по фазам (формулы 2.7, 2.9, 2.12)
  Блок 4  — Генераторы межпакетных интервалов (формулы 2.14, 2.15, 2.18, 2.19)
  Блок 5  — Модель пачечной структуры APP-фазы (формула 2.17)
  Блок 6  — Скрытый канал: тайминговый вектор (формула 3.1)
  Блок 7  — Скрытый канал: длиновый вектор (формулы 3.12-3.13)
  Блок 8  — Генератор направления пакетов d_i (дополнение к модели)
  Блок 9  — Оркестратор сессии (склеивает все блоки)
  Блок 10 — Дискретизация и признаковая матрица (раздел 3, формулы агрегации)
  Блок 11 — Экспорт в CSV / визуализация
  Блок 12 — Точка входа и CLI
"""

# ══════════════════════════════════════════════════════════════════════════════╗
# БЛОК 0: ИМПОРТ И КОНСТАНТЫ ПРОТОКОЛА                                          ║
# ══════════════════════════════════════════════════════════════════════════════╝

import numpy as np
from numpy.random import default_rng
from scipy import stats
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Tuple
import csv
import json
import sys
import argparse

# ---------------------------------------------------------------------------
# Константы протокола TLS 1.3 (RFC 8446)
# ---------------------------------------------------------------------------

# Формула 2.5: L_packet = IP(20) + TCP(20) + TLS_header(5) + L_enc
IP_HEADER_BYTES   = 20    # IPv4 без опций
TCP_HEADER_BYTES  = 20    # TCP без опций
TLS_HEADER_BYTES  = 5     # ContentType(1) + LegacyVersion(2) + Length(2)
PROTOCOL_OVERHEAD = IP_HEADER_BYTES + TCP_HEADER_BYTES + TLS_HEADER_BYTES  # = 45

# RFC 8446 §5.2: inner ContentType (1 байт) + AEAD-тег (16 байт для AES-GCM)
AEAD_TAG_BYTES         = 16
INNER_CONTENT_TYPE     = 1
ENCRYPTION_OVERHEAD    = AEAD_TAG_BYTES + INNER_CONTENT_TYPE  # = 17

# Формула 2.6: допустимый диапазон длин пакетов
L_PACKET_MIN = 46       # 45 + 1 (минимальный L_enc)
L_PACKET_MAX = 16429    # 45 + 2^14

# Формула 2.10: максимум при MTU = 1500
MTU = 1500
L_ENC_MAX_MTU = MTU - IP_HEADER_BYTES - TCP_HEADER_BYTES - TLS_HEADER_BYTES  # = 1455

# TCP keepalive probe (без TLS payload): IP(20) + TCP(20) = 40 байт
TCP_KEEPALIVE_SIZE = 40


# ══════════════════════════════════════════════════════════════════════════════╗
# БЛОК 1: ПАРАМЕТРЫ РАСПРЕДЕЛЕНИЙ                                               ║
# ═══════════════════════════════════════════════════════════════════════════════
#                                                                               ║
# Все параметры собраны в один dataclass для удобства калибровки.               ║
# Ссылки на формулы указаны в комментариях к каждому полю.                      ║
# ══════════════════════════════════════════════════════════════════════════════╝

@dataclass
class ModelParams:
    """
    Полный набор параметров математической модели трафика.
    Значения по умолчанию взяты из дипломной работы.
    """

    # --- Длины пакетов Handshake-фазы, формула (2.7) ---
    # ClientHello:        U(250, 500)     — зависит от расширений клиента
    hs_ch_len_min: int = 250
    hs_ch_len_max: int = 500

    # ServerHello:        U(160, 230)     — фиксированная структура + key_share
    hs_sh_len_min: int = 160
    hs_sh_len_max: int = 230

    # Certificate:        U(700, 15000)   — зависит от цепочки сертификатов
    hs_cert_len_min: int = 700
    hs_cert_len_max: int = 15000

    # CertificateVerify:  U(126, 578)     — зависит от алгоритма подписи
    hs_certv_len_min: int = 126
    hs_certv_len_max: int = 578

    # Finished:           детерминированное множество {94, 110}
    hs_fin_lengths: Tuple[int, ...] = (94, 110)

    # --- Длины пакетов IDLE-фазы, формула (2.9) ---
    # Дискретная смесь: 40 байт (p=0.6), 46 байт (p=0.3), U(56,90) (p=0.1)
    idle_len_values: Tuple[int, ...] = (40, 46)       # фиксированные размеры
    idle_len_probs:  Tuple[float, ...] = (0.6, 0.3)   # вероятности фиксированных
    idle_uniform_prob: float = 0.1                      # вероятность U(56, 90)
    idle_uniform_min: int = 56
    idle_uniform_max: int = 90

    # --- Длины пакетов APP-фазы, формула (2.12) ---
    # Бимодальная смесь: N(1500, 30²) с π₁=0.85 + N(500, 100²) с π₂=0.15
    app_len_mu1: float = 1500.0     # полные пакеты (MTU)
    app_len_sigma1: float = 30.0    # TSO-разброс
    app_len_pi1: float = 0.85       # доля полных пакетов

    app_len_mu2: float = 500.0      # неполные (HTTP headers, API responses)
    app_len_sigma2: float = 100.0   # вариативность HTTP

    # --- Межпакетные интервалы HS-фазы, формула (2.14) ---
    # Lognormal(μ=1.5, σ=0.8) мс  — криптообработка ECDHE
    hs_iat_mu: float = 1.5
    hs_iat_sigma: float = 0.8

    # --- Межпакетные интервалы IDLE-фазы, формула (2.15) ---
    # Lognormal(μ=10.7, σ=0.6) мс — TCP keepalive таймер
    # Медиана ≈ e^10.7 ≈ 44 000 мс (44 секунды)
    idle_iat_mu: float = 10.7
    idle_iat_sigma: float = 0.6

    # --- Межпакетные интервалы APP-фазы (внутри пачки), формула (2.18) ---
    # Gamma(κ=2.0, θ=0.3) мс
    # E[Δt] = 0.6 мс, σ = 0.42 мс, мода = 0.3 мс
    app_iat_kappa: float = 2.0
    app_iat_theta: float = 0.3

    # --- Межпачечные интервалы APP-фазы (burst gap), формула (2.19) ---
    # Lognormal(μ=3.0, σ=1.0) мс
    # Медиана ≈ e³ ≈ 20 мс
    app_burst_gap_mu: float = 3.0
    app_burst_gap_sigma: float = 1.0

    # --- Число пакетов в пачке, формула (2.17) ---
    # Gamma(k=2.0, θ=15)
    # E[M] = 30 пакетов, мода = 15 пакетов
    burst_size_k: float = 2.0
    burst_size_theta: float = 15.0

    # --- Параметры скрытого таймингового канала, формулы (3.1)–(3.10) ---
    timing_delta_ms: float = 0.27    # δ = амплитуда модуляции, мс (из таблицы 3)
    timing_p_inject: float = 0.20    # p_inject — вероятность инъекции

    # --- Параметры скрытого длинового канала, формулы (3.12)–(3.14) ---
    length_gamma_bytes: int = 15     # γ = амплитуда модуляции паддинга, байт
    length_p_inject: float = 0.20    # p_inject — вероятность инъекции
    natural_padding_max: int = 16    # η ~ U(0, 16) — естественный паддинг

    # --- Параметры сессии (дополнение к модели) ---
    num_app_bursts_min: int = 5      # минимум пачек в APP-фазе
    num_app_bursts_max: int = 50     # максимум пачек
    num_idle_periods_min: int = 0    # IDLE-периоды между APP-вспышками
    num_idle_periods_max: int = 3
    idle_packets_per_period_min: int = 1
    idle_packets_per_period_max: int = 5

    # --- Дискретизация для признаковой матрицы ---
    # τ = 0.06 мс (раздел 3: τ = E[Δt_APP]/10 = 0.6/10)
    tau_ms: float = 0.06
    # T_ω = 1 с — длина окна
    T_omega_s: float = 1.0

    # --- Воспроизводимость ---
    seed: Optional[int] = None


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 2: КОНЕЧНЫЙ АВТОМАТ TLS 1.3
# ═══════════════════════════════════════════════════════════════════════════════
#
# Формула (2.1):  A_TLS1.3 = (Q, Σ, δ, q_init, F)
# Таблица 1:      функция переходов δ для полного рукопожатия
# ═══════════════════════════════════════════════════════════════════════════════

class TLSState(Enum):
    """
    Множество состояний Q = {q_init, q_CH, q_SH, q_cert, q_certv, q_fin, q_app, q_close}
    """
    Q_INIT  = auto()   # начальное состояние
    Q_CH    = auto()   # ClientHello отправлен
    Q_SH    = auto()   # ServerHello получен
    Q_CERT  = auto()   # Certificate получен
    Q_CERTV = auto()   # CertificateVerify получен
    Q_FIN   = auto()   # Finished (сервер) получен
    Q_APP   = auto()   # Application Data (сессия установлена)  ← F = {q_app}
    Q_CLOSE = auto()   # alert(close_notify) — сессия закрыта


class TLSMessage(Enum):
    """
    Алфавит сообщений Σ
    """
    CLIENT_HELLO      = auto()
    SERVER_HELLO      = auto()
    CERTIFICATE       = auto()
    CERTIFICATE_VERIFY = auto()
    FINISHED_SERVER   = auto()
    FINISHED_CLIENT   = auto()
    APPLICATION_DATA  = auto()
    CLOSE_NOTIFY      = auto()


class Phase(Enum):
    """
    Фазы сессии, формула (2.3):
      HS   — если q(t) ∈ {q_CH, q_SH, q_cert, q_certv, q_fin}
      APP  — если q(t) = q_app
      IDLE — если q(t) = q_app и нет пакетов в течение ~60 с
    """
    HS   = "handshake"
    APP  = "application"
    IDLE = "idle"


# Таблица 1: функция переходов δ(q, σ) → q'
TRANSITION_TABLE = {
    (TLSState.Q_INIT,  TLSMessage.CLIENT_HELLO):       TLSState.Q_CH,
    (TLSState.Q_CH,    TLSMessage.SERVER_HELLO):        TLSState.Q_SH,
    (TLSState.Q_SH,    TLSMessage.CERTIFICATE):         TLSState.Q_CERT,
    (TLSState.Q_CERT,  TLSMessage.CERTIFICATE_VERIFY):  TLSState.Q_CERTV,
    (TLSState.Q_CERTV, TLSMessage.FINISHED_SERVER):     TLSState.Q_FIN,
    (TLSState.Q_FIN,   TLSMessage.FINISHED_CLIENT):     TLSState.Q_APP,
    (TLSState.Q_APP,   TLSMessage.APPLICATION_DATA):    TLSState.Q_APP,
    (TLSState.Q_APP,   TLSMessage.CLOSE_NOTIFY):        TLSState.Q_CLOSE,
}

# Последовательность сообщений полного рукопожатия (RFC 8446 §2.1):
#   Client → Server:  ClientHello
#   Server → Client:  ServerHello, Certificate, CertificateVerify, Finished
#   Client → Server:  Finished
HANDSHAKE_SEQUENCE = [
    (TLSMessage.CLIENT_HELLO,       0),  # (сообщение, направление: 0=C→S, 1=S→C)
    (TLSMessage.SERVER_HELLO,       1),
    (TLSMessage.CERTIFICATE,        1),
    (TLSMessage.CERTIFICATE_VERIFY, 1),
    (TLSMessage.FINISHED_SERVER,    1),
    (TLSMessage.FINISHED_CLIENT,    0),
]


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 3: ГЕНЕРАТОРЫ ДЛИН ПАКЕТОВ ПО ФАЗАМ
# ═══════════════════════════════════════════════════════════════════════════════

class PacketLengthGenerator:
    """
    Генерирует длины пакетов L_i для каждой фазы сессии.
    Все длины — полные (L_packet), включая IP + TCP + TLS header.
    """

    def __init__(self, params: ModelParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng

    # --- Handshake-фаза, формула (2.7) ---
    def handshake_length(self, msg: TLSMessage) -> int:
        """
        L_i^HS зависит от типа сообщения:
          ClientHello:       U(250, 500)
          ServerHello:       U(160, 230)
          Certificate:       U(700, 15000)
          CertificateVerify: U(126, 578)
          Finished:          {94, 110} равновероятно
        """
        if msg == TLSMessage.CLIENT_HELLO:
            return int(self.rng.uniform(self.p.hs_ch_len_min, self.p.hs_ch_len_max))

        elif msg == TLSMessage.SERVER_HELLO:
            return int(self.rng.uniform(self.p.hs_sh_len_min, self.p.hs_sh_len_max))

        elif msg == TLSMessage.CERTIFICATE:
            return int(self.rng.uniform(self.p.hs_cert_len_min, self.p.hs_cert_len_max))

        elif msg == TLSMessage.CERTIFICATE_VERIFY:
            return int(self.rng.uniform(self.p.hs_certv_len_min, self.p.hs_certv_len_max))

        elif msg in (TLSMessage.FINISHED_SERVER, TLSMessage.FINISHED_CLIENT):
            return int(self.rng.choice(self.p.hs_fin_lengths))

        else:
            raise ValueError(f"Неизвестное HS-сообщение: {msg}")

    # --- IDLE-фаза, формула (2.9) ---
    def idle_length(self) -> int:
        """
        L_i^IDLE — дискретная смесь:
          40 байт   с вероятностью 0.6   (TCP keepalive probe)
          46 байт   с вероятностью 0.3   (TLS empty record)
          U(56, 90) с вероятностью 0.1   (управляющие TLS-сообщения)
        """
        u = self.rng.random()
        cumulative = 0.0

        for val, prob in zip(self.p.idle_len_values, self.p.idle_len_probs):
            cumulative += prob
            if u < cumulative:
                return val

        # Оставшаяся вероятность → U(56, 90)
        return int(self.rng.uniform(self.p.idle_uniform_min, self.p.idle_uniform_max))

    # --- APP-фаза, формула (2.12) ---
    def app_length(self, padding_headroom: int = 0) -> int:
        """
        L_i^APP — бимодальная смесь:
          N(1500, 30²)  с вероятностью π₁ = 0.85  (полные пакеты, MTU)
          N(500, 100²)  с вероятностью π₂ = 0.15  (неполные: HTTP headers, API)

        ВАЖНО: Результат обрезается до допустимого диапазона [46, MTU - headroom],
        поскольку нормальное распределение может выдать значения вне границ
        формулы (2.6). Параметр padding_headroom резервирует место для паддинга
        (естественного η_i и управляемого γ), чтобы последующее добавление
        паддинга не клиппировалось по MTU.

        Аргументы:
            padding_headroom: максимальный паддинг, который будет добавлен позже (байт)
        """
        pi1 = self.p.app_len_pi1

        if self.rng.random() < pi1:
            # Компонента 1: полные пакеты у MTU
            L = self.rng.normal(self.p.app_len_mu1, self.p.app_len_sigma1)
        else:
            # Компонента 2: неполные пакеты
            L = self.rng.normal(self.p.app_len_mu2, self.p.app_len_sigma2)

        # Обрезка по физическим ограничениям с учётом запаса под паддинг
        upper = MTU - padding_headroom
        L = np.clip(L, L_PACKET_MIN, upper)
        return int(round(L))


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 4: ГЕНЕРАТОРЫ МЕЖПАКЕТНЫХ ИНТЕРВАЛОВ
# ═══════════════════════════════════════════════════════════════════════════════

class InterArrivalGenerator:
    """
    Генерирует межпакетные интервалы Δt_i для каждой фазы сессии.

    Формула (2.13):  Δt_i = t_proc + t_queue + t_prop + t_trans

    Вместо моделирования каждой компоненты отдельно, используем агрегированные
    эмпирические распределения по фазам (t_queue включён неявно).
    """

    def __init__(self, params: ModelParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng

    # --- HS-фаза, формула (2.14) ---
    def handshake_iat(self) -> float:
        """
        Δt_i^HS ~ Lognormal(μ=1.5, σ=0.8) мс
        Доминирует t_proc (ECDHE), медиана ≈ 4.5 мс.

        numpy.random.lognormal принимает μ и σ параметра *логарифма*,
        что совпадает с обозначениями в дипломе.
        """
        return self.rng.lognormal(self.p.hs_iat_mu, self.p.hs_iat_sigma)

    # --- IDLE-фаза, формула (2.15) ---
    def idle_iat(self) -> float:
        """
        Δt_i^IDLE ~ Lognormal(μ=10.7, σ=0.6) мс
        Медиана = e^10.7 ≈ 44 000 мс (44 с) — TCP keepalive.
        """
        return self.rng.lognormal(self.p.idle_iat_mu, self.p.idle_iat_sigma)

    # --- APP-фаза (внутри пачки), формула (2.18) ---
    def app_intra_burst_iat(self) -> float:
        """
        Δt_i^APP ~ Gamma(κ=2.0, θ=0.3) мс
        E[Δt] = κ·θ = 0.6 мс, σ = √(κ)·θ = 0.42 мс, мода = (κ-1)·θ = 0.3 мс.

        numpy.random.gamma(shape, scale) — shape=κ, scale=θ.
        """
        return self.rng.gamma(self.p.app_iat_kappa, self.p.app_iat_theta)

    # --- APP-фаза (между пачками), формула (2.19) ---
    def app_inter_burst_gap(self) -> float:
        """
        Δt^burst_gap ~ Lognormal(μ=3.0, σ=1.0) мс
        Медиана = e³ ≈ 20 мс, E[Δt^gap] ≈ 33 мс.
        """
        return self.rng.lognormal(self.p.app_burst_gap_mu, self.p.app_burst_gap_sigma)


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 5: МОДЕЛЬ ПАЧЕЧНОЙ СТРУКТУРЫ APP-ФАЗЫ
# ═══════════════════════════════════════════════════════════════════════════════

class BurstModel:
    """
    Моделирует пачечную (burst) структуру TCP-трафика в APP-фазе.

    Формула (2.17):  M ~ Gamma(k=2.0, θ=15)
      E[M] = k·θ = 30 пакетов
      мода = (k-1)·θ = 15 пакетов

    Пачка возникает из-за:
      1) TCP congestion window — отправитель шлёт cwnd сегментов подряд
      2) TCP Delayed ACK — получатель задерживает ACK до 200 мс
    """

    def __init__(self, params: ModelParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng

    def sample_burst_size(self) -> int:
        """
        Сэмплирует число пакетов M в одной пачке.
        Минимум 1 пакет (Gamma может выдать дробное значение < 1).
        """
        M = self.rng.gamma(self.p.burst_size_k, self.p.burst_size_theta)
        return max(1, int(round(M)))


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 6: СКРЫТЫЙ КАНАЛ — ТАЙМИНГОВЫЙ ВЕКТОР
# ═══════════════════════════════════════════════════════════════════════════════

class TimingCovertChannel:
    """
    Модель таймингового скрытого канала (раздел 3, формулы 3.1–3.10).

    Формула (3.1):
        Δt'_i = Δt_i + δ · (b_{k(i)} - 1/2) · I_inject(i)

    где:
        δ > 0          — амплитуда модуляции (мс)
        b_{k(i)} ∈ {0,1} — бит скрытого сообщения
        I_inject(i) ~ Bernoulli(p_inject) — индикатор инъекции
        k(i) = Σ_{j=1}^{i} I_inject(j) — индекс бита

    Ограничения:
        (3.2): δ < σ_{Δt}^APP = 0.42 мс     — маскировка шумом
        (3.9): p_inject · δ² < 0.0144         — KL-дивергенция < ε=0.01
        (3.4): δ < 2·(Q_{0.99} - E[Δt]) ≈ 2.78 мс  — автоматически выполняется
    """

    def __init__(self, params: ModelParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng
        self._validate_constraints()

    def _validate_constraints(self):
        """Проверяет ограничения скрытности из раздела 3."""
        delta = self.p.timing_delta_ms
        p_inj = self.p.timing_p_inject
        sigma_app = np.sqrt(self.p.app_iat_kappa) * self.p.app_iat_theta  # формула (3.3)

        # Ограничение (3.2): δ < σ_{Δt}^APP
        if delta >= sigma_app:
            print(f"⚠ ВНИМАНИЕ: δ={delta:.3f} мс ≥ σ_APP={sigma_app:.3f} мс — "
                  f"нарушение ограничения скрытности (3.2)")

        # Ограничение (3.9): KL < ε = 0.01
        kl = (p_inj * delta**2) / (8 * sigma_app**2)
        if kl >= 0.01:
            print(f"⚠ ВНИМАНИЕ: KL={kl:.4f} ≥ 0.01 — "
                  f"нарушение ограничения KL-дивергенции (3.9)")

        # Информационная ёмкость, формула (3.7)–(3.8)
        snr = delta / (2 * sigma_app)
        p_e = stats.norm.sf(snr)                         # Q(SNR)
        C = 1 - stats.entropy([p_e, 1 - p_e], base=2)    # 1 - H_b(p_e)

        # Частота пакетов в APP-фазе
        f_app = 1.0 / (self.p.app_iat_kappa * self.p.app_iat_theta * 1e-3)  # пакетов/с
        R_max = f_app * p_inj * C

        print(f"ℹ  Тайминговый канал: δ={delta:.2f} мс, p_inject={p_inj:.2f}, "
              f"KL={kl:.4f}, SNR={snr:.3f}, C={C:.3f} бит/симв, "
              f"R_max={R_max:.1f} бит/с")

    def inject(self, delta_t: float, bit: int, inject_flag: bool) -> float:
        """
        Применяет формулу (3.1) к одному межпакетному интервалу.

        Аргументы:
            delta_t:     исходный Δt_i (мс)
            bit:         b_{k(i)} ∈ {0, 1}
            inject_flag: I_inject(i) — True если инъекция активна

        Возвращает:
            Δt'_i — модифицированный интервал (мс), всегда > 0
        """
        if not inject_flag:
            return delta_t

        # Формула (3.1): Δt'_i = Δt_i + δ · (b - 0.5) · I_inject
        shift = self.p.timing_delta_ms * (bit - 0.5)
        modified = delta_t + shift

        # Гарантия Δt'_i > 0 (неявное требование в разделе 3)
        return max(modified, 1e-6)

    def should_inject(self) -> bool:
        """Сэмплирует I_inject(i) ~ Bernoulli(p_inject)."""
        return self.rng.random() < self.p.timing_p_inject


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 7: СКРЫТЫЙ КАНАЛ — ДЛИНОВЫЙ ВЕКТОР
# ═══════════════════════════════════════════════════════════════════════════════

class LengthCovertChannel:
    """
    Модель скрытого канала через длину пакета (формулы 3.11–3.14).

    Формула (3.12):
        pad_i = γ · b_{k(i)} · I_inject(i) + η_i

    где:
        γ > 0             — амплитуда модуляции паддинга (байт)
        η_i ~ U(0, 16)    — естественный случайный паддинг (OpenSSL)
        I_inject(i) ~ Bernoulli(p_inject)

    Формула (3.13) — итоговая длина:
        L'_i = 45 + L_app + 1 + 16 + γ·b·I_inject + η_i
             = 62 + L_app + γ·b·I_inject + η_i

    Ограничение (3.14):
        γ < 16 — иначе диапазоны паддинга при b=0 и b=1 не пересекаются
                  и канал обнаруживается тривиально.
    """

    def __init__(self, params: ModelParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng
        self._validate_constraints()

    def _validate_constraints(self):
        """Проверяет строгое ограничение (3.14): γ < 16."""
        gamma = self.p.length_gamma_bytes
        if gamma >= 16:
            print(f"⚠ ВНИМАНИЕ: γ={gamma} ≥ 16 — канал тривиально обнаруживается!")

        # Диапазоны паддинга
        # b=0: pad ∈ [0, 16]
        # b=1: pad ∈ [γ, γ+16]
        # Перекрытие: [γ, 16] — ненулевое при γ < 16
        overlap = max(0, 16 - gamma)
        print(f"ℹ  Длиновый канал: γ={gamma} байт, "
              f"перекрытие диапазонов = {overlap} байт, "
              f"p_inject={self.p.length_p_inject:.2f}")

    def compute_padding(self, bit: int, inject_flag: bool) -> int:
        """
        Вычисляет итоговый паддинг по формуле (3.12).

        Возвращает:
            pad_i — общий паддинг (байт)
        """
        # Естественный паддинг η_i ~ U(0, 16) — целые байты
        eta = self.rng.integers(0, self.p.natural_padding_max + 1)

        if inject_flag:
            # Управляемый паддинг: γ · b_{k(i)}
            controlled = self.p.length_gamma_bytes * bit
        else:
            controlled = 0

        return controlled + eta

    def modify_length(self, L_original: int, bit: int, inject_flag: bool) -> int:
        """
        Применяет длиновую модуляцию к пакету.

        Формула (3.13):
            L'_i = L_original + γ·b·I_inject + η_i

        Аргументы:
            L_original: базовая длина пакета (уже включает IP+TCP+TLS overhead)
            bit:        b_{k(i)} ∈ {0, 1}
            inject_flag: I_inject(i)

        Возвращает:
            L'_i — модифицированная длина, обрезанная до [46, 1500]
        """
        padding = self.compute_padding(bit, inject_flag)
        L_modified = L_original + padding

        # Обрезка по MTU (пакеты > 1500 фрагментируются, формула 2.11)
        return int(np.clip(L_modified, L_PACKET_MIN, MTU))

    def should_inject(self) -> bool:
        """Сэмплирует I_inject(i) ~ Bernoulli(p_inject)."""
        return self.rng.random() < self.p.length_p_inject


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 8: ГЕНЕРАТОР НАПРАВЛЕНИЯ ПАКЕТОВ
# ═══════════════════════════════════════════════════════════════════════════════

class DirectionGenerator:
    """
    Генерирует направление d_i ∈ {0, 1} для каждого пакета.
      0 = client → server
      1 = server → client

    ПРИМЕЧАНИЕ: В дипломе d_i определён в формуле (1.2), но не моделируется
    эксплицитно по фазам. Данный блок — дополнение к модели, необходимое
    для генерации реалистичного трафика.

    Для APP-фазы используется простая модель «запрос-ответ»:
      - Пачка начинается с нескольких клиентских пакетов (запрос)
      - Затем следует серия серверных пакетов (ответ)
      - Пропорция ~15% C→S, ~85% S→C (типичный HTTP-трафик)
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def app_burst_directions(self, burst_size: int) -> List[int]:
        """
        Генерирует последовательность направлений для одной пачки APP-фазы.

        Модель «запрос → ответ»:
          - Первые 1-3 пакета: client → server (запрос)
          - Остальные: server → client (ответ, bulk data)
        """
        if burst_size <= 0:
            return []

        # Число клиентских пакетов в начале пачки (запрос)
        n_client = min(self.rng.integers(1, 4), burst_size)
        n_server = burst_size - n_client

        # 0 = C→S, 1 = S→C
        directions = [0] * n_client + [1] * n_server
        return directions

    def idle_direction(self) -> int:
        """
        В IDLE-фазе keepalive может идти в обоих направлениях.
        Клиент чаще инициирует: P(C→S) = 0.7
        """
        return 0 if self.rng.random() < 0.7 else 1


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 9: ОРКЕСТРАТОР СЕССИИ
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Packet:
    """Единичная запись трафика: один пакет с полным набором метрик."""
    timestamp_ms: float     # абсолютное время t_i (мс)
    delta_t_ms: float       # межпакетный интервал Δt_i (мс)
    length: int             # длина L_i (байт)
    direction: int          # d_i ∈ {0=C→S, 1=S→C}
    phase: Phase            # текущая фаза {HS, APP, IDLE}
    state: TLSState         # текущее состояние DFA
    covert_timing: bool     # True если тайминг модифицирован
    covert_length: bool     # True если длина модифицирована
    injected_bit: int       # переданный бит (-1 если нет инъекции)


class SessionGenerator:
    """
    Оркестратор: генерирует полную TLS 1.3 сессию как последовательность пакетов.

    Порядок фаз (формулы 2.2–2.3):
      1. Handshake (HS):  6 пакетов детерминированной последовательности
      2. Цикл APP/IDLE:   N_bursts пачек APP, между которыми могут быть IDLE-периоды
      3. Close:           alert(close_notify)

    Поддерживает три режима генерации:
      - "clean"    — легитимный трафик без скрытых каналов
      - "timing"   — инъекция таймингового канала (формула 3.1)
      - "length"   — инъекция длинового канала (формула 3.12)
    """

    def __init__(self, params: ModelParams, mode: str = "clean",
                 secret_bits: Optional[List[int]] = None):
        """
        Аргументы:
            params:      параметры модели
            mode:        "clean" | "timing" | "length"
            secret_bits: битовая последовательность для скрытого канала
                         (генерируется случайно, если не задана)
        """
        self.p = params
        self.mode = mode
        self.rng = default_rng(params.seed)

        # Инициализация генераторов (блоки 3–8)
        self.len_gen = PacketLengthGenerator(params, self.rng)
        self.iat_gen = InterArrivalGenerator(params, self.rng)
        self.burst_model = BurstModel(params, self.rng)
        self.dir_gen = DirectionGenerator(self.rng)

        # Скрытые каналы (блоки 6–7)
        self.timing_cc = TimingCovertChannel(params, self.rng) if mode == "timing" else None
        self.length_cc = LengthCovertChannel(params, self.rng) if mode == "length" else None

        # Битовая последовательность для передачи
        if secret_bits is not None:
            self.secret_bits = list(secret_bits)
        else:
            # По умолчанию — 1000 случайных бит
            self.secret_bits = list(self.rng.integers(0, 2, size=1000))
        self.bit_index = 0

        # Состояние DFA
        self.state = TLSState.Q_INIT
        self.current_time_ms = 0.0

    def _next_bit(self) -> int:
        """Извлекает следующий бит из скрытого сообщения (циклически)."""
        bit = self.secret_bits[self.bit_index % len(self.secret_bits)]
        self.bit_index += 1
        return bit

    def _transition(self, msg: TLSMessage):
        """Выполняет переход DFA по таблице 1."""
        key = (self.state, msg)
        if key not in TRANSITION_TABLE:
            raise ValueError(f"Невалидный переход: {self.state} × {msg}")
        self.state = TRANSITION_TABLE[key]

    # --- Генерация Handshake-фазы ---
    def _generate_handshake(self) -> List[Packet]:
        """
        Генерирует 6 пакетов полного рукопожатия TLS 1.3.
        Последовательность сообщений и направления фиксированы (RFC 8446 §2.1).
        """
        packets = []

        for msg, direction in HANDSHAKE_SEQUENCE:
            # Переход DFA
            self._transition(msg)

            # Длина пакета — формула (2.7)
            length = self.len_gen.handshake_length(msg)

            # Межпакетный интервал — формула (2.14)
            if packets:  # первый пакет сессии: Δt = 0
                delta_t = self.iat_gen.handshake_iat()
            else:
                delta_t = 0.0

            self.current_time_ms += delta_t

            packets.append(Packet(
                timestamp_ms=self.current_time_ms,
                delta_t_ms=delta_t,
                length=length,
                direction=direction,
                phase=Phase.HS,
                state=self.state,
                covert_timing=False,
                covert_length=False,
                injected_bit=-1,
            ))

        return packets

    # --- Генерация одной пачки APP-фазы ---
    def _generate_app_burst(self, first_delta_t: Optional[float] = None) -> List[Packet]:
        """
        Генерирует одну пачку (burst) пакетов APP-фазы.

        Использует:
          - BurstModel для числа пакетов M (формула 2.17)
          - PacketLengthGenerator.app_length() для L_i (формула 2.12)
          - InterArrivalGenerator.app_intra_burst_iat() для Δt_i (формула 2.18)
          - DirectionGenerator для d_i
          - Естественный паддинг η_i ~ U(0,16) (OpenSSL record_padding_cb)
          - Скрытые каналы (формулы 3.1 / 3.12) если mode != "clean"

        Аргументы:
            first_delta_t: если задан, используется как Δt первого пакета пачки
                           (межпачечный gap, формула 2.19), чтобы delta_t_ms
                           совпадало с t_i − t_{i−1} по формуле (1.2).
        """
        burst_size = self.burst_model.sample_burst_size()
        directions = self.dir_gen.app_burst_directions(burst_size)
        packets = []

        # Максимальный паддинг для резервирования места в базовой длине:
        # в режиме length: γ + natural_padding_max (максимум при b=1)
        # в остальных режимах: natural_padding_max (только η_i)
        if self.length_cc is not None:
            padding_headroom = self.p.length_gamma_bytes + self.p.natural_padding_max
        else:
            padding_headroom = self.p.natural_padding_max

        for idx in range(burst_size):
            # Базовая длина пакета с запасом под паддинг (формула 2.12)
            length = self.len_gen.app_length(padding_headroom=padding_headroom)
            # Первый пакет пачки (burst_idx > 0) получает межпачечный gap как Δt,
            # остальные — внутрипачечный интервал (формула 2.18)
            if idx == 0 and first_delta_t is not None:
                delta_t = first_delta_t
            else:
                delta_t = self.iat_gen.app_intra_burst_iat()
            direction = directions[idx]

            covert_t = False
            covert_l = False
            injected_bit = -1

            # --- Инъекция таймингового канала (формула 3.1) ---
            if self.timing_cc is not None:
                inject_flag = self.timing_cc.should_inject()
                if inject_flag:
                    bit = self._next_bit()
                    delta_t = self.timing_cc.inject(delta_t, bit, inject_flag=True)
                    covert_t = True
                    injected_bit = bit

            # --- Инъекция длинового канала (формула 3.12) ---
            if self.length_cc is not None:
                inject_flag = self.length_cc.should_inject()
                if inject_flag:
                    bit = self._next_bit()
                    length = self.length_cc.modify_length(length, bit, inject_flag=True)
                    covert_l = True
                    injected_bit = bit
                else:
                    # Нет инъекции — но естественный паддинг η_i всё равно добавляется
                    length = self.length_cc.modify_length(length, 0, inject_flag=False)
            else:
                # clean/timing режим: добавляем только естественный паддинг η_i ~ U(0, 16)
                eta = self.rng.integers(0, self.p.natural_padding_max + 1)
                length = int(np.clip(length + eta, L_PACKET_MIN, MTU))

            self.current_time_ms += delta_t

            packets.append(Packet(
                timestamp_ms=self.current_time_ms,
                delta_t_ms=delta_t,
                length=length,
                direction=direction,
                phase=Phase.APP,
                state=self.state,
                covert_timing=covert_t,
                covert_length=covert_l,
                injected_bit=injected_bit,
            ))

        return packets

    # --- Генерация IDLE-периода ---
    def _generate_idle_period(self) -> List[Packet]:
        """
        Генерирует несколько пакетов IDLE-фазы (keepalive/empty records).

        Формулы:
          - Длина: (2.9)
          - Интервал: (2.15)
        """
        n_packets = self.rng.integers(
            self.p.idle_packets_per_period_min,
            self.p.idle_packets_per_period_max + 1
        )
        packets = []

        for _ in range(n_packets):
            length = self.len_gen.idle_length()
            delta_t = self.iat_gen.idle_iat()
            direction = self.dir_gen.idle_direction()

            self.current_time_ms += delta_t

            packets.append(Packet(
                timestamp_ms=self.current_time_ms,
                delta_t_ms=delta_t,
                length=length,
                direction=direction,
                phase=Phase.IDLE,
                state=self.state,
                covert_timing=False,
                covert_length=False,
                injected_bit=-1,
            ))

        return packets

    # --- Генерация полной сессии ---
    def generate(self) -> List[Packet]:
        """
        Генерирует полную TLS 1.3 сессию.

        Структура (формула 2.2):
          [0, T] = HS ∪ (APP₁ ∪ IDLE₁ ∪ APP₂ ∪ IDLE₂ ∪ ... ∪ APPₙ)
        """
        all_packets = []

        # ──── Фаза 1: Handshake ────
        hs_packets = self._generate_handshake()
        all_packets.extend(hs_packets)

        # ──── Фаза 2: APP/IDLE цикл ────
        n_bursts = self.rng.integers(self.p.num_app_bursts_min,
                                      self.p.num_app_bursts_max + 1)
        n_idle = self.rng.integers(self.p.num_idle_periods_min,
                                    self.p.num_idle_periods_max + 1)

        # Случайно распределяем IDLE-периоды между APP-пачками
        idle_positions = sorted(self.rng.choice(
            range(1, n_bursts), size=min(n_idle, n_bursts - 1), replace=False
        )) if n_idle > 0 and n_bursts > 1 else []

        for burst_idx in range(n_bursts):
            # Межпачечный интервал (формула 2.19): передаётся как first_delta_t
            # первого пакета пачки, чтобы delta_t_ms = t_i − t_{i−1} (формула 1.2)
            if burst_idx > 0:
                gap = self.iat_gen.app_inter_burst_gap()
                burst_packets = self._generate_app_burst(first_delta_t=gap)
            else:
                burst_packets = self._generate_app_burst()
            all_packets.extend(burst_packets)

            # Вставляем IDLE-период, если позиция совпадает
            if burst_idx + 1 in idle_positions:
                idle_packets = self._generate_idle_period()
                all_packets.extend(idle_packets)

        # ──── Фаза 3: Close ────
        self._transition(TLSMessage.CLOSE_NOTIFY)
        close_delta_t = self.iat_gen.app_intra_burst_iat()
        self.current_time_ms += close_delta_t

        all_packets.append(Packet(
            timestamp_ms=self.current_time_ms,
            delta_t_ms=close_delta_t,
            length=64,  # alert(close_notify): 45 + L_enc, где L_enc = 2 (alert) + 1 (inner CT) + 16 (AEAD) = 19
            direction=0,
            phase=Phase.APP,
            state=self.state,
            covert_timing=False,
            covert_length=False,
            injected_bit=-1,
        ))

        return all_packets


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 10: ДИСКРЕТИЗАЦИЯ И ПРИЗНАКОВАЯ МАТРИЦА
# ═══════════════════════════════════════════════════════════════════════════════

class FeatureMatrixBuilder:
    """
    Строит матрицу признаков X ∈ R^{M × 3} для окна T_ω.

    Три компоненты (раздел 3, формулы дискретизации):

      x_L[n]  = (1/τ) · Σ L_i           — нормированный поток байт
      x_Δt[n] = (1/|I_n|) · Σ Δt_i      — средний межпакетный интервал
      x_d[n]  = (1/|I_n|) · Σ d_i        — доля входящих (S→C) пакетов

    где I_n = {i : t_i ∈ [nτ, (n+1)τ)} — индексы пакетов в n-м бине.

    Шаг дискретизации:
      τ = E[Δt^APP] / 10 = 0.06 мс

    Число бинов в окне T_ω = 1 с:
      M = ⌊T_ω / τ⌋ = ⌊1 / 0.00006⌋ = 16 666
    """

    def __init__(self, params: ModelParams):
        self.tau_ms = params.tau_ms
        self.T_omega_ms = params.T_omega_s * 1000.0  # перевод в мс
        self.M = int(self.T_omega_ms / self.tau_ms)   # число бинов

    def build(self, packets: List[Packet],
              window_start_ms: float = None) -> np.ndarray:
        """
        Строит матрицу X ∈ R^{M × 3} из списка пакетов.

        Аргументы:
            packets:         список Packet (может покрывать > T_ω)
            window_start_ms: начало окна (по умолчанию — первый APP-пакет)

        Возвращает:
            numpy.ndarray shape (M, 3) с колонками [x_L, x_Δt, x_d]
        """
        # Определяем начало окна
        if window_start_ms is None:
            app_packets = [p for p in packets if p.phase == Phase.APP]
            if not app_packets:
                return np.zeros((self.M, 3))
            window_start_ms = app_packets[0].timestamp_ms

        window_end_ms = window_start_ms + self.T_omega_ms

        # Инициализация аккумуляторов
        sum_L = np.zeros(self.M)       # сумма длин в бине
        sum_dt = np.zeros(self.M)      # сумма интервалов в бине
        sum_d = np.zeros(self.M)       # сумма направлений в бине
        count = np.zeros(self.M)       # |I_n| — число пакетов в бине

        # Распределяем пакеты по бинам
        for pkt in packets:
            if pkt.timestamp_ms < window_start_ms or pkt.timestamp_ms >= window_end_ms:
                continue

            # Индекс бина: n = ⌊(t_i - window_start) / τ⌋
            n = int((pkt.timestamp_ms - window_start_ms) / self.tau_ms)
            n = min(n, self.M - 1)  # защита от граничных случаев

            sum_L[n] += pkt.length
            sum_dt[n] += pkt.delta_t_ms
            sum_d[n] += pkt.direction
            count[n] += 1

        # Вычисляем агрегированные признаки
        X = np.zeros((self.M, 3))

        # x_L[n] = (1/τ) · Σ L_i  — нормированный байтовый поток
        X[:, 0] = sum_L / self.tau_ms

        # x_Δt[n] = (1/|I_n|) · Σ Δt_i  — среднее (0 если бин пуст)
        mask = count > 0
        X[mask, 1] = sum_dt[mask] / count[mask]

        # x_d[n] = (1/|I_n|) · Σ d_i  — доля S→C пакетов
        X[mask, 2] = sum_d[mask] / count[mask]

        return X


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 11: ЭКСПОРТ И ВИЗУАЛИЗАЦИЯ
# ═══════════════════════════════════════════════════════════════════════════════

def export_packets_csv(packets: List[Packet], filepath: str):
    """
    Экспортирует пакеты в CSV для дальнейшего анализа.
    Формат: timestamp_ms, delta_t_ms, length, direction, phase, state,
            covert_timing, covert_length, injected_bit
    """
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp_ms", "delta_t_ms", "length", "direction",
            "phase", "state", "covert_timing", "covert_length", "injected_bit"
        ])
        for p in packets:
            writer.writerow([
                f"{p.timestamp_ms:.4f}",
                f"{p.delta_t_ms:.4f}",
                p.length,
                p.direction,
                p.phase.value,
                p.state.name,
                int(p.covert_timing),
                int(p.covert_length),
                p.injected_bit,
            ])


def export_feature_matrix_csv(X: np.ndarray, filepath: str, tau_ms: float):
    """Экспортирует признаковую матрицу X в CSV."""
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bin_index", "time_ms", "x_L", "x_delta_t", "x_d"])
        for n in range(X.shape[0]):
            writer.writerow([
                n,
                f"{n * tau_ms:.4f}",
                f"{X[n, 0]:.4f}",
                f"{X[n, 1]:.6f}",
                f"{X[n, 2]:.4f}",
            ])


def print_session_summary(packets: List[Packet], mode: str):
    """Выводит статистику сгенерированной сессии."""
    n_total = len(packets)
    n_hs = sum(1 for p in packets if p.phase == Phase.HS)
    n_app = sum(1 for p in packets if p.phase == Phase.APP)
    n_idle = sum(1 for p in packets if p.phase == Phase.IDLE)

    duration_ms = packets[-1].timestamp_ms - packets[0].timestamp_ms
    duration_s = duration_ms / 1000.0

    app_packets = [p for p in packets if p.phase == Phase.APP]
    if app_packets:
        app_lengths = [p.length for p in app_packets]
        app_iats = [p.delta_t_ms for p in app_packets if p.delta_t_ms > 0]
    else:
        app_lengths = [0]
        app_iats = [0]

    n_covert_t = sum(1 for p in packets if p.covert_timing)
    n_covert_l = sum(1 for p in packets if p.covert_length)
    n_bits = sum(1 for p in packets if p.injected_bit >= 0)

    print("\n" + "=" * 70)
    print(f"  СТАТИСТИКА СЕССИИ (режим: {mode})")
    print("=" * 70)
    print(f"  Всего пакетов:        {n_total}")
    print(f"    Handshake:          {n_hs}")
    print(f"    Application:        {n_app}")
    print(f"    Idle:               {n_idle}")
    print(f"  Длительность:         {duration_s:.3f} с ({duration_ms:.1f} мс)")
    print(f"  Частота (APP):        {len(app_packets)/max(duration_s,1e-9):.0f} пакетов/с")
    print(f"  Длины APP-пакетов:")
    print(f"    среднее:            {np.mean(app_lengths):.0f} байт")
    print(f"    σ:                  {np.std(app_lengths):.0f} байт")
    print(f"    мин/макс:           {min(app_lengths)} / {max(app_lengths)}")
    print(f"  Интервалы APP (> 0):")
    print(f"    среднее:            {np.mean(app_iats):.3f} мс")
    print(f"    σ:                  {np.std(app_iats):.3f} мс")
    if mode != "clean":
        print(f"  Скрытый канал:")
        print(f"    пакетов с инъекцией (timing): {n_covert_t}")
        print(f"    пакетов с инъекцией (length): {n_covert_l}")
        print(f"    бит передано:                 {n_bits}")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════════
# БЛОК 12: ТОЧКА ВХОДА И CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Генератор синтетического TLS 1.3 трафика",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  # Легитимный трафик, 5 сессий
  python tls13_traffic_generator.py --mode clean --sessions 5

  # Трафик с тайминговым скрытым каналом
  python tls13_traffic_generator.py --mode timing --delta 0.27 --p-inject 0.2

  # Трафик с длиновым скрытым каналом
  python tls13_traffic_generator.py --mode length --gamma 15 --p-inject 0.2

  # С фиксированным seed для воспроизводимости
  python tls13_traffic_generator.py --mode timing --seed 42
        """
    )

    parser.add_argument("--mode", choices=["clean", "timing", "length"],
                        default="clean", help="Режим генерации (default: clean)")
    parser.add_argument("--sessions", type=int, default=1,
                        help="Число сессий (default: 1)")
    parser.add_argument("--delta", type=float, default=0.27,
                        help="δ — амплитуда таймингового канала, мс (default: 0.27)")
    parser.add_argument("--gamma", type=int, default=15,
                        help="γ — амплитуда длинового канала, байт (default: 15)")
    parser.add_argument("--p-inject", type=float, default=0.20,
                        help="p_inject — вероятность инъекции (default: 0.20)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed для воспроизводимости (default: None)")
    parser.add_argument("--out-packets", type=str, default="packets.csv",
                        help="Путь для CSV пакетов (default: packets.csv)")
    parser.add_argument("--out-features", type=str, default="features.csv",
                        help="Путь для CSV признаков (default: features.csv)")
    parser.add_argument("--quiet", action="store_true",
                        help="Подавить вывод статистики")

    args = parser.parse_args()

    # Конфигурируем параметры модели
    params = ModelParams(
        timing_delta_ms=args.delta,
        timing_p_inject=args.p_inject,
        length_gamma_bytes=args.gamma,
        length_p_inject=args.p_inject,
        seed=args.seed,
    )

    all_packets = []

    for session_idx in range(args.sessions):
        if not args.quiet:
            print(f"\n▶ Генерация сессии {session_idx + 1}/{args.sessions}...")

        # Для каждой сессии обновляем seed (если задан)
        if args.seed is not None:
            params.seed = args.seed + session_idx

        gen = SessionGenerator(params, mode=args.mode)
        packets = gen.generate()
        all_packets.extend(packets)

        if not args.quiet:
            print_session_summary(packets, args.mode)

    # Экспорт пакетов
    export_packets_csv(all_packets, args.out_packets)
    if not args.quiet:
        print(f"\n✓ Пакеты сохранены:  {args.out_packets}")

    # Построение и экспорт признаковой матрицы (только APP-фаза)
    builder = FeatureMatrixBuilder(params)
    X = builder.build(all_packets)
    export_feature_matrix_csv(X, args.out_features, params.tau_ms)
    if not args.quiet:
        print(f"✓ Признаки сохранены: {args.out_features}")
        print(f"  Размер матрицы X:   {X.shape[0]} × {X.shape[1]}  "
              f"(M={X.shape[0]} бинов, τ={params.tau_ms} мс)")

    return all_packets


if __name__ == "__main__":
    main()