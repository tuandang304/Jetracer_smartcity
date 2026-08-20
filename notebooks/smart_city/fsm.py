# -*- coding: utf-8 -*-
"""Máy trạng thái điều hướng đô thị - báo cáo main.pdf, Mục III-C.

FSM là chỗ duy nhất trong hệ thống được phép quyết định "dừng hay đi" và "rời
giao lộ theo hướng nào". Nó nhận danh sách detection đã chuẩn hoá cùng kết quả
dò vạch dừng, rồi trả về một `Decision`. Tầng điều khiển không bao giờ tự suy
luận về luật giao thông.

Luật (báo cáo, Mục III-C):

    STOPPED_RED  <=>  R ∧ ¬(P_L ∨ P_R),  nhả khi  G ∨ ¬R
    biển báo lệnh   -> đặt c = 1, 0, 2 (thẳng, trái, phải)
    biển báo cấm    -> loại hướng bị cấm khỏi tập lệnh hợp lệ
    khi dừng        -> ga = 0, góc lái vẫn giữ theo quỹ đạo dự định

Hai chỗ cài đặt này đi xa hơn báo cáo, đều có lý do gắn với bảng điểm:

1. **Lọc thời gian bất đối xứng.** Mục VII của báo cáo nhận rằng FSM không có
   bộ nhớ giữa các frame nên một frame trượt cũng đủ nhả trạng thái đèn đỏ, và
   nói rằng lọc thời gian sẽ khắc phục được "với cái giá là độ trễ quyết định".
   Cái giá đó chỉ tồn tại nếu lọc cả hai chiều. Vào STOPPED_RED vẫn tức thì
   (1 frame), chỉ chiều RỜI trạng thái mới cần nhiều frame xác nhận - nên chiều
   nguy hiểm không mất thêm mili giây nào.
2. **Khử nhầm đèn đỏ / biển cấm theo hình học** thay vì chặn toàn cục
   (xem `prohibition.py`).
"""

import time

from . import config
from . import prohibition as prohibition_utils


class Decision(object):
    """Kết quả một chu kỳ FSM."""

    __slots__ = (
        'state', 'command', 'must_stop', 'events', 'active', 'reason',
        'signs_read', 'forbidden',
    )

    def __init__(self, state, command, must_stop, events, active, reason,
                 signs_read, forbidden):
        self.state = state
        self.command = command
        self.must_stop = must_stop
        self.events = events
        self.active = active                  # detection đang chi phối quyết định
        self.reason = reason
        self.signs_read = signs_read
        self.forbidden = forbidden

    def __repr__(self):
        return '<Decision %s cmd=%s stop=%s reason=%s>' % (
            self.state, self.command, self.must_stop, self.reason
        )


class _SignTrack(object):
    """Theo dõi một lớp biển báo qua các frame để đếm số biển ĐỌC ĐƯỢC.

    Cùng một biển sẽ xuất hiện trong hàng chục frame liên tiếp; nếu đếm theo
    frame thì n_read sẽ vô nghĩa. Một "lần xuất hiện" kết thúc khi lớp đó biến
    mất khỏi các detection hợp lệ lâu hơn `SIGN_GAP_S`.
    """

    __slots__ = ('count', 'last_seen', 'acted')

    def __init__(self):
        self.count = 0
        self.last_seen = -1e9
        self.acted = False


class SmartCityFSM(object):
    """FSM cho bài Smart City."""

    def __init__(
        self,
        confirm_frames=None,
        red_release_frames=None,
        red_min_dwell_s=None,
        command_hold_s=None,
        sign_gap_s=None,
        count_lights_as_signs=None,
    ):
        self.confirm_frames = (
            config.SIGN_CONFIRM_FRAMES if confirm_frames is None else confirm_frames
        )
        self.red_release_frames = (
            config.RED_RELEASE_FRAMES if red_release_frames is None
            else red_release_frames
        )
        self.red_min_dwell_s = (
            config.RED_MIN_DWELL_S if red_min_dwell_s is None else red_min_dwell_s
        )
        self.command_hold_s = (
            config.COMMAND_HOLD_S if command_hold_s is None else command_hold_s
        )
        self.sign_gap_s = config.SIGN_GAP_S if sign_gap_s is None else sign_gap_s
        self.count_lights_as_signs = (
            config.COUNT_LIGHTS_AS_SIGNS if count_lights_as_signs is None
            else count_lights_as_signs
        )

        self.reset()

    # -- vòng đời lượt chạy -------------------------------------------------

    def reset(self):
        self.state = config.STATE_WAIT_START
        self.command = config.DEFAULT_COMMAND
        self.forbidden = None

        self._tracks = {}
        self._red_frames = 0
        self._release_frames = 0
        self._red_entered_at = None
        self._red_warned = False
        self._red_episode_violation = False
        self._command_set_at = -1e9
        self._command_source = 'default'

        self.signs_read = 0
        self.lights_obeyed = 0
        self.stop_line_violations = 0
        self.run_started_at = None
        self.run_finished_at = None
        self.history = []

    def start(self, now=None):
        """Nhận hiệu lệnh xuất phát của BTC."""
        now = time.monotonic() if now is None else now
        if self.state == config.STATE_WAIT_START:
            self.state = config.STATE_DRIVING
            self.run_started_at = now
            self._log('run_start', '', now)

    def finish(self, now=None, detail='finish zone'):
        """Xe đã vào vùng kết thúc (hoặc hết giờ)."""
        now = time.monotonic() if now is None else now
        if self.state != config.STATE_FINISHED:
            self.state = config.STATE_FINISHED
            self.run_finished_at = now
            self._log('run_finish', detail, now)

    def elapsed(self, now=None):
        if self.run_started_at is None:
            return 0.0
        end = self.run_finished_at
        if end is None:
            end = time.monotonic() if now is None else now
        return max(0.0, end - self.run_started_at)

    # -- tiện ích -----------------------------------------------------------

    def _log(self, event_type, detail, now):
        entry = {'type': event_type, 'detail': detail, 'time': now}
        self.history.append(entry)
        return entry

    @staticmethod
    def is_relevant(det):
        """Detection này có thực sự dành cho xe đang chạy không?

        Lọc bỏ biển ở quá xa (bbox nhỏ), biển sát mép ảnh (thuộc làn khác) và
        biển nằm quá cao trong ảnh (chưa tới tầm quyết định).
        """
        if det['area_norm'] < config.min_area_norm(det['class_name']):
            return False
        if not (config.ROI_X_MIN <= det['cx_norm'] <= config.ROI_X_MAX):
            return False
        if det['bottom_norm'] < config.MIN_BOTTOM_Y_NORM:
            return False
        return True

    def _track(self, class_name):
        track = self._tracks.get(class_name)
        if track is None:
            track = _SignTrack()
            self._tracks[class_name] = track
        return track

    def _observe(self, class_name, now):
        """Cập nhật bộ đếm frame liên tiếp; trả về True khi vừa đủ để chốt."""
        track = self._track(class_name)
        if now - track.last_seen > self.sign_gap_s:
            track.count = 0
            track.acted = False
        track.count += 1
        track.last_seen = now
        return track.count >= self.confirm_frames and not track.acted

    def _mark_acted(self, class_name):
        self._track(class_name).acted = True

    # -- chu kỳ chính -------------------------------------------------------

    def update(self, detections, stop_line=None, now=None, moving=True,
               available=None):
        """Chạy một chu kỳ FSM.

        detections : list dict chuẩn từ `detector.SignDetector`
        stop_line  : dict từ `stop_line.StopLineDetector` (có thể None)
        moving     : xe có đang lăn bánh ở chu kỳ trước không (để bắt lỗi cán vạch)
        available  : tập hướng khả thi theo hình học đường (có thể None)
        """
        now = time.monotonic() if now is None else now
        events = []

        if self.state in (config.STATE_WAIT_START, config.STATE_FINISHED):
            must_stop = True
            return Decision(
                self.state, self.command, must_stop, events, None,
                'chưa xuất phát' if self.state == config.STATE_WAIT_START
                else 'đã kết thúc',
                self.signs_read, self.forbidden,
            )

        gated = [d for d in (detections or []) if self.is_relevant(d)]

        reds = [d for d in gated if d['role'] == config.ROLE_LIGHT_RED]
        greens = [d for d in gated if d['role'] == config.ROLE_LIGHT_GREEN]
        prohibitions = [d for d in gated if d['role'] == config.ROLE_PROHIBITION]
        mandatories = [d for d in gated if d['role'] == config.ROLE_MANDATORY]

        # Khử nhầm: bỏ những "đèn đỏ" thực chất là biển cấm đi ngược chiều.
        kept_reds = []
        for red in reds:
            if prohibition_utils.suppresses_red(prohibitions, red):
                events.append(self._log(
                    'red_suppressed',
                    'trùng biển cấm conf=%.2f' % red['confidence'], now,
                ))
            else:
                kept_reds.append(red)
        reds = kept_reds

        has_red = len(reds) > 0
        has_green = len(greens) > 0

        active = None
        if reds:
            active = max(reds, key=lambda d: d['area_norm'])

        # --- 1. Đèn tín hiệu, chiều vào/ra bất đối xứng --------------------
        if self.state == config.STATE_DRIVING:
            self._release_frames = 0
            if has_red:
                self._red_frames += 1
                if self._red_frames >= config.RED_ENTER_FRAMES:
                    self.state = config.STATE_STOPPED_RED
                    self._red_entered_at = now
                    self._red_warned = False
                    self._red_episode_violation = False
                    self._mark_acted('red-light')
                    self.lights_obeyed += 1
                    if self.count_lights_as_signs:
                        self.signs_read += 1
                    events.append(self._log(
                        'red_stop', 'conf=%.2f' % active['confidence'], now,
                    ))
            else:
                self._red_frames = 0

        elif self.state == config.STATE_STOPPED_RED:
            self._red_frames = 0
            dwell = now - (self._red_entered_at or now)

            if has_green or not has_red:
                self._release_frames += 1
            else:
                self._release_frames = 0

            if (self._release_frames >= self.red_release_frames
                    and dwell >= self.red_min_dwell_s):
                self.state = config.STATE_DRIVING
                self._release_frames = 0
                if has_green:
                    self._mark_acted('green-light')
                events.append(self._log(
                    'red_release',
                    'đèn xanh' if has_green else 'không còn đèn đỏ', now,
                ))
            elif dwell >= config.RED_WAIT_WARN_S and not self._red_warned:
                self._red_warned = True
                events.append(self._log(
                    'red_wait_timeout', 'đã dừng %.0f s' % dwell, now,
                ))

        must_stop = self.state == config.STATE_STOPPED_RED

        # --- 2. Cán vạch dừng khi đang đèn đỏ (đề bài 4.8, -10 điểm) -------
        if (has_red and moving and stop_line and stop_line.get('found')
                and not self._red_episode_violation
                and stop_line['y_norm'] >= config.STOP_LINE_VIOLATION_Y):
            self._red_episode_violation = True
            self.stop_line_violations += 1
            events.append(self._log(
                'stop_line_violation',
                'y=%.2f khi đèn đỏ' % stop_line['y_norm'], now,
            ))

        # --- 3. Biển báo lệnh -> chốt hướng rời giao lộ --------------------
        reason = 'bám đường'
        if mandatories:
            best = max(mandatories, key=lambda d: d['area_norm'])
            if self._observe(best['class_name'], now):
                self._mark_acted(best['class_name'])
                command = config.MANDATORY_TO_COMMAND[best['class_name']]
                self._set_command(command, 'mandatory', now, events)
                self.signs_read += 1
                events.append(self._log(
                    'sign_read',
                    '%s conf=%.2f' % (best['class_name'], best['confidence']), now,
                ))
                active = best
                reason = 'biển báo lệnh %s' % best['class_name']

        # --- 4. Biển cấm -> loại một hướng --------------------------------
        elif prohibitions:
            best = max(prohibitions, key=lambda d: d['area_norm'])
            if self._observe(best['class_name'], now):
                self._mark_acted(best['class_name'])
                forbidden = prohibition_utils.forbidden_direction(best)
                confidence = prohibition_utils.direction_confidence(best)
                self.forbidden = forbidden
                command = self._choose_allowed(forbidden, available)
                self._set_command(command, 'prohibition', now, events)
                self.signs_read += 1
                events.append(self._log(
                    'sign_read',
                    'prohibition-sign conf=%.2f' % best['confidence'], now,
                ))
                events.append(self._log(
                    'prohibition_applied',
                    'cấm %s (chắc chắn %.2f) -> chọn %s'
                    % (forbidden, confidence, command), now,
                ))
                active = best
                reason = 'biển cấm hướng %s' % forbidden

        # --- 5. Hết thời gian giữ lệnh thì quay về mặc định ----------------
        if (self._command_source != 'default'
                and now - self._command_set_at > self.command_hold_s):
            self._set_command(config.DEFAULT_COMMAND, 'default', now, events)
            self.forbidden = None

        if must_stop:
            reason = 'đèn đỏ - dừng trước vạch'
            if reds:
                active = max(reds, key=lambda d: d['area_norm'])

        return Decision(
            self.state, self.command, must_stop, events, active, reason,
            self.signs_read, self.forbidden,
        )

    # -- lựa chọn lệnh ------------------------------------------------------

    def _choose_allowed(self, forbidden, available):
        """Hướng hợp lệ tốt nhất sau khi loại hướng bị cấm."""
        candidates = [c for c in config.ROUTE_COMMANDS if c != forbidden]
        if available:
            feasible = [c for c in candidates if c in available]
            if feasible:
                candidates = feasible
        for command in config.COMMAND_FALLBACK_ORDER:
            if command in candidates:
                return command
        return candidates[0] if candidates else config.DEFAULT_COMMAND

    def _set_command(self, command, source, now, events):
        previous = self.command
        changed = command != previous

        # Luôn gia hạn thời gian giữ lệnh, kể cả khi hướng không đổi: biển báo
        # vừa xác nhận lại chính hướng hiện tại thì lệnh đó vẫn phải giữ qua hết
        # giao lộ. Nhưng chỉ GHI SỰ KIỆN khi hướng thực sự đổi - "STRAIGHT ->
        # STRAIGHT" chỉ làm nhiễu log mà BTC sẽ phải đọc.
        self.command = command
        self._command_source = source
        self._command_set_at = now

        if changed:
            events.append(self._log(
                'command_set', '%s -> %s (%s)' % (previous, command, source), now,
            ))
