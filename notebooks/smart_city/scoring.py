# -*- coding: utf-8 -*-
"""Mô hình chấm điểm - đề bài Mục 3.6, 4.7, 5 và Bảng I của báo cáo.

Có hai lý do để mô hình điểm nằm trong mã nguồn chứ không nằm trong đầu:

1. **Định giá được từng lỗi.** Cả hai công thức đều tuyến tính từng khúc, nên
   chi phí biên của mỗi chế độ hỏng quy ra được thành "bao nhiêu giây lái xe"
   (Bảng I của báo cáo). Con số đó quyết định cách chỉnh xe: ở Smart City, một
   biển báo bị bỏ sót đắt bằng 70-140 s chạy, nên **chạy chậm mà đọc đủ biển
   luôn thắng chạy nhanh**. Ở Speed Track thì ngược lại.
2. **Chấm lại được từ log.** `score_from_log()` chấm một lượt chạy từ chính file
   CSV đã ghi, nên đội tự biết điểm trước khi BTC công bố.

MỘT CHỖ VÊNH TRONG ĐỀ BÀI (báo cáo cũng đã ghi nhận, chú thích 1)
-----------------------------------------------------------------
Mục 4.7 viết:  Điểm biển báo = số biển đọc được * (Tổng số biển / 70).
Thay chính ví dụ của đề (Mục 8: đọc đủ biển, được 70 điểm) vào công thức đó thì
với N = 5 ra 5 * (5/70) = 0.36 điểm, không phải 70.
Cách đọc duy nhất khớp cả hai ví dụ trong đề là:

    Điểm biển báo = số biển đọc được * (70 / Tổng số biển),  tối đa 70.

Module này dùng cách đọc thứ hai (`literal=False`, mặc định) và vẫn giữ lại
cách đọc theo mặt chữ (`literal=True`) để đối chiếu nếu BTC làm rõ khác đi.
"""

import math

from . import config


# ---------------------------------------------------------------------------
# Smart City (đề bài, Mục 4.7)
# ---------------------------------------------------------------------------

def sign_score(signs_read, num_signs, literal=False):
    """Điểm biển báo, tối đa 70."""
    if num_signs <= 0:
        return 0.0
    if literal:
        score = signs_read * (float(num_signs) / config.SIGN_SCORE_TOTAL)
    else:
        score = signs_read * (config.SIGN_SCORE_TOTAL / float(num_signs))
    return min(config.SIGN_SCORE_TOTAL, max(0.0, score))


def time_score(elapsed_s, stepwise=True):
    """Điểm thời gian, bắt đầu từ 30 và trừ 1 điểm mỗi 10 giây, không âm.

    `stepwise=True` bám đúng mặt chữ của đề ("cứ mỗi 10 giây ... trừ 1 điểm").
    `stepwise=False` dùng dạng liên tục 30 - 0.1*T như trong báo cáo; hai cách
    trùng nhau tại các mốc 10 giây và lệch tối đa 1 điểm ở giữa.
    """
    if stepwise:
        steps = math.floor(max(0.0, elapsed_s) / config.TIME_STEP_S)
        penalty = steps * config.TIME_PENALTY_PER_STEP
    else:
        penalty = max(0.0, elapsed_s) * (
            config.TIME_PENALTY_PER_STEP / config.TIME_STEP_S
        )
    return max(0.0, config.TIME_SCORE_MAX - penalty)


def smart_city_score(
    signs_read,
    num_signs,
    elapsed_s,
    stop_line_violations=0,
    extra_penalty=0.0,
    crossed_on_red=False,
    literal=False,
    stepwise=True,
):
    """Điểm một lượt Smart City.

    Vượt đèn đỏ làm HỦY lượt chạy (Mục 4.8) - trả về 0 và ghi rõ lý do, chứ
    không trừ điểm.
    """
    if crossed_on_red:
        return {
            'sign_score': 0.0,
            'time_score': 0.0,
            'penalty': 0.0,
            'total': 0.0,
            'weighted': 0.0,
            'void': True,
            'reason': 'vượt đèn đỏ - hủy lượt chạy (đề bài Mục 4.8)',
        }

    signs = sign_score(signs_read, num_signs, literal=literal)
    timing = time_score(elapsed_s, stepwise=stepwise)
    penalty = (
        stop_line_violations * config.PENALTY_NO_STOP_AT_LINE + extra_penalty
    )
    total = max(0.0, signs + timing - penalty)

    return {
        'sign_score': signs,
        'time_score': timing,
        'penalty': penalty,
        'total': total,
        'weighted': total * config.SMART_CITY_WEIGHT,
        'void': False,
        'reason': '',
    }


# ---------------------------------------------------------------------------
# Speed Track (đề bài, Mục 3.6) - để so sánh chi phí biên giữa hai bài
# ---------------------------------------------------------------------------

def speed_track_score(
    checkpoints,
    mean_fps,
    elapsed_s,
    lane_departures=0,
    false_starts=0,
    wrong_direction=False,
    add_penalty_time=False,
):
    """Điểm một lượt Speed Track.

    `elapsed_s` là "Thời gian hoàn thành" theo định nghĩa ở Mục 2.4 của đề bài,
    tức là ĐÃ cộng thời gian phạt (+15 s mỗi lần lệch lane, +10 s mỗi lần xuất
    phát sớm). Ví dụ ở Mục 8 của đề dùng đúng nghĩa này: 100 giây với 1 lần lệch
    lane vẫn cho 40 điểm thời gian.

    Nếu chỉ có thời gian thô từ đồng hồ bấm tay thì truyền
    `add_penalty_time=True` để hàm tự cộng phần phạt vào.
    """
    if wrong_direction:
        return {
            'checkpoint_score': 0.0, 'fps_score': 0.0, 'time_score': 0.0,
            'penalty': 0.0, 'total': 0.0, 'weighted': 0.0, 'void': True,
            'reason': 'đi ngược chiều - hủy lượt chạy (đề bài Mục 3.7)',
        }

    checkpoint_score = min(3, max(0, checkpoints)) * 10.0
    fps_score = 10.0 if mean_fps >= 20.0 else 0.0

    total_time = elapsed_s
    if add_penalty_time:
        total_time += lane_departures * 15.0 + false_starts * 10.0
    timing = max(0.0, 60.0 - math.floor(total_time / 10.0) * 2.0)

    penalty = (lane_departures + false_starts) * 10.0
    total = max(0.0, checkpoint_score + fps_score + timing - penalty)

    return {
        'checkpoint_score': checkpoint_score,
        'fps_score': fps_score,
        'time_score': timing,
        'penalty': penalty,
        'total': total,
        'weighted': total * config.SPEED_TRACK_WEIGHT,
        'void': False,
        'reason': '',
    }


def final_score(speed_track_total, smart_city_total):
    """Tổng điểm chung cuộc (đề bài, Mục 5). Tối đa 70."""
    return (
        speed_track_total * config.SPEED_TRACK_WEIGHT
        + smart_city_total * config.SMART_CITY_WEIGHT
    )


# ---------------------------------------------------------------------------
# Chi phí biên - Bảng I của báo cáo
# ---------------------------------------------------------------------------

def marginal_costs(num_signs=5):
    """Chi phí mỗi chế độ hỏng, quy ra điểm và ra giây lái xe tương đương.

    Đây là bảng dùng để quyết định chiến lược. Ở Smart City thời gian chỉ đáng
    0.1 điểm/giây, nên một biển báo bị bỏ sót ngang với 70-140 giây chạy xe.
    """
    speed_rate = 0.2      # điểm mỗi giây (2 điểm / 10 s)
    city_rate = 0.1       # điểm mỗi giây (1 điểm / 10 s)

    rows = [
        ('Speed Track', 'Lệch lane (-10 điểm, +15 s)',
         10.0 + 15.0 * speed_rate, speed_rate),
        ('Speed Track', 'Xuất phát sớm (-10 điểm, +10 s)',
         10.0 + 10.0 * speed_rate, speed_rate),
        ('Speed Track', 'Bỏ lỡ checkpoint', 10.0, speed_rate),
        ('Speed Track', 'Mất thưởng FPS >= 20', 10.0, speed_rate),
        ('Smart City', 'Một biển báo không đọc được (N = %d)' % num_signs,
         config.SIGN_SCORE_TOTAL / float(num_signs), city_rate),
        ('Smart City', 'Không dừng trước vạch khi đèn đỏ',
         config.PENALTY_NO_STOP_AT_LINE, city_rate),
    ]

    table = []
    for event_task, name, points, rate in rows:
        table.append({
            'task': event_task,
            'event': name,
            'points': round(points, 2),
            'equivalent_seconds': round(points / rate, 1),
        })
    table.append({
        'task': 'Smart City', 'event': 'Vượt đèn đỏ',
        'points': float('inf'), 'equivalent_seconds': float('inf'),
    })
    return table


def format_marginal_costs(num_signs=5):
    lines = ['%-12s %-42s %8s %12s'
             % ('Bài thi', 'Sự kiện', 'Điểm', 'Giây tđ')]
    lines.append('-' * 78)
    for row in marginal_costs(num_signs):
        points = 'hủy lượt' if row['points'] == float('inf') \
            else '%8.1f' % row['points']
        seconds = '-' if row['equivalent_seconds'] == float('inf') \
            else '%12.0f' % row['equivalent_seconds']
        lines.append('%-12s %-42s %8s %12s'
                     % (row['task'], row['event'], points, seconds))
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Chấm lại từ log
# ---------------------------------------------------------------------------

def score_from_log(rows, num_signs, literal=False, stepwise=True):
    """Chấm một lượt Smart City từ các dòng CSV do `run_logger` ghi ra."""
    if not rows:
        return smart_city_score(0, num_signs, 0.0)

    signs_read = 0
    elapsed = 0.0
    for row in rows:
        try:
            signs_read = max(signs_read, int(float(row.get('signs_read') or 0)))
            elapsed = max(elapsed, float(row.get('elapsed_s') or 0.0))
        except (TypeError, ValueError):
            continue

    violations = sum(
        1 for row in rows if (row.get('event') or '') == 'stop_line_violation'
    )
    crossed = any(
        (row.get('event') or '') == 'crossed_on_red' for row in rows
    )

    return smart_city_score(
        signs_read, num_signs, elapsed,
        stop_line_violations=violations,
        crossed_on_red=crossed,
        literal=literal,
        stepwise=stepwise,
    )


if __name__ == '__main__':
    print(format_marginal_costs(5))
    print()
    print('Ví dụ trong đề (Mục 8):')
    example = smart_city_score(signs_read=5, num_signs=5, elapsed_s=80.0)
    print('  Smart City : biển %.0f + thời gian %.0f = %.0f điểm (đề bài: 92)'
          % (example['sign_score'], example['time_score'], example['total']))
    speed = speed_track_score(
        checkpoints=3, mean_fps=22.0, elapsed_s=100.0, lane_departures=1
    )
    print('  Speed Track: %.0f + %.0f + %.0f - %.0f = %.0f điểm (đề bài: 70)'
          % (speed['checkpoint_score'], speed['fps_score'], speed['time_score'],
             speed['penalty'], speed['total']))
