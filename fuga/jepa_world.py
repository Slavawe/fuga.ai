"""H-JEPA как отдельный модуль мира: predict/learn вне байтового шага стека.

Модуль владеет только состоянием H-JEPA (траектория SDR-гипервекторов,
предсказание, счётчики); веса и буферы живут в FugaWorkspace. UnifiedStack.step
его не вызывает - H-JEPA не входит в граф байтового лосса.
"""
import array

from fuga.workspace import SDR_WORDS

HJ_TRAJ_MAX = 8  # минимум 4 нужен hj_predict, 8 хватает всем уровням (ctx 4/3/2)


class JepaWorldModule:
    """predict по траектории + learn на невырожденной паре (sentinel не трогаем)."""

    def __init__(self, ws, traj_max=HJ_TRAJ_MAX):
        self.ws = ws
        self.traj_max = int(traj_max)
        self.traj = []
        self.pred = array.array("Q", [0] * SDR_WORDS)
        self.last_loss = float("nan")
        self.skips = 0

    @staticmethod
    def overlap(a, b):
        """Доля общих единичных битов от большего битсета (0..1)."""
        inter = sum(int(x & y).bit_count() for x, y in zip(a, b))
        denom = max(sum(int(x).bit_count() for x in a), sum(int(x).bit_count() for x in b))
        return inter / denom if denom else 0.0

    def observe(self, actual_sdr):
        """predict по траектории, learn на невырожденной паре; вернуть pred SDR."""
        traj = self.traj
        n = len(traj)
        if n >= 4:
            flat = array.array("Q", [0] * (n * SDR_WORDS))
            for i, slot in enumerate(traj):
                flat[i * SDR_WORDS:(i + 1) * SDR_WORDS] = slot
            try:
                hv = self.ws.hj_predict(flat, n)
                self.pred = array.array("Q", hv[:SDR_WORDS])
            except NotImplementedError:
                self.skips += 1  # sentinel: RNG-ветка, состояние не выдумываем

        degenerate = (not any(actual_sdr)) or (
            n > 0 and self.overlap(actual_sdr, traj[-1]) > 0.95)
        if n >= 2 and not degenerate:
            flat = array.array("Q", [0] * (n * SDR_WORDS))
            for i, slot in enumerate(traj):
                flat[i * SDR_WORDS:(i + 1) * SDR_WORDS] = slot
            try:
                losses = self.ws.hj_learn(flat, n, actual_sdr)
                self.last_loss = float(sum(losses) / max(len(losses), 1))
            except NotImplementedError:
                self.skips += 1
                self.last_loss = float("nan")
        else:
            self.skips += 1
            self.last_loss = float("nan")
        traj.append(array.array("Q", actual_sdr))
        if len(traj) > self.traj_max:
            del traj[0]
        return self.pred

    def reset(self):
        """Сброс потокового состояния (TBPTT): траектория и предсказание."""
        self.traj = []
        self.pred = array.array("Q", [0] * SDR_WORDS)
        self.last_loss = float("nan")
