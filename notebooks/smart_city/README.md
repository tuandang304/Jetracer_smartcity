# Bài 2 — Smart City

> 📋 **Cần biết làm gì tiếp theo, hoặc cách chạy ngày thi?**
> Xem [`HUONG_DAN_SMART_CITY.md`](../../HUONG_DAN_SMART_CITY.md) ở thư mục gốc —
> tài liệu này chỉ giải thích **vì sao** hệ thống được thiết kế như vậy.

Giải bài Smart City của **Jetson AI Racer Challenge 2026**, cài đặt theo kiến
trúc trong báo cáo `main.pdf` ("Kalman-Filtered Stanley Control and
Command-Conditioned Trajectory Planning for Scaled Autonomous Driving on the
NVIDIA Jetson Nano", Mục III-C).

```
camera ──► vạch dừng (CV cổ điển) ──► nhận diện biển báo (YOLOv8) ──► FSM
                                                                      │
   chấp hành ◄── Pure Pursuit ◄── bám làn (CV cổ điển) ◄──────────────┘
                                   (lệnh rẽ + cường độ do FSM chốt)
```

Bám làn dùng **xử lý ảnh cổ điển, không cần dữ liệu huấn luyện** (Mục 7 bên
dưới). Mô hình quỹ đạo có điều kiện của báo cáo vẫn được hỗ trợ và sẽ tự động
được dùng nếu `models/lane_conditioned.onnx` tồn tại, nhưng không bắt buộc.

FSM chạy **trước** mô hình quỹ đạo, vì mô hình được điều kiện hoá theo lệnh
tuyến đường mà FSM vừa chốt. Đảo thứ tự thì lệnh dùng để suy luận trễ mất một
frame — ngay tại giao lộ, chỗ nhạy cảm nhất.

---

## 1. Chạy

```bash
# Trên xe (Jetson Nano) — mô hình thực thi "frame mới nhất" đúng như báo cáo
roslaunch jetracer smart_city.launch signs:=5
rostopic pub -1 /smart_city/start std_msgs/Bool "data: true"   # hiệu lệnh xuất phát
rostopic echo /smart_city/status                               # theo dõi

# Chạy khô: nạp mô hình, xử lý ảnh thật, KHÔNG cấp điện cho motor
roslaunch jetracer smart_city.launch dry_run:=true

# Vòng lặp tự kéo frame (tiện cho notebook / terminal)
cd notebooks && python3 run_smart_city.py --signs 5

# Chạy thử trên PC, không cần ROS, không cần xe
python3 run_smart_city.py --images ../data/train/images --limit 200 \
        --record ../logs/offline.avi
```

Trong notebook:

```python
from smart_city import build_stack
stack = build_stack(dry_run=True)     # đổi thành False khi thi thật
stack['runner'].start()
stack['runner'].spin()
```

Lần đầu clone repo về Jetson, cấp quyền chạy cho hai script (roslaunch tìm node
theo bit thực thi):

```bash
chmod +x scripts/smart_city_node.py notebooks/run_smart_city.py
```

### Trước giờ thi — bắt buộc

Chạy `dry_run:=true` **một lần** để TensorRT build engine vào `notebooks/trt_cache`.
Lần build đầu mất vài phút; nếu bỏ qua bước này thì frame đầu tiên của lượt thi
sẽ đứng hình đúng lúc đồng hồ đã chạy.

Nếu build engine bị OOM (Nano chỉ có 4 GB dùng chung cho cả CPU và GPU), hạ
`TRT_WORKSPACE_BYTES` trong `config.py` từ 1 GiB xuống 512 MB — chỉ chậm khâu
build, không ảnh hưởng độ chính xác.

---

## 2. Bảng điểm quyết định cách chỉnh xe

`scoring.py` cài đặt công thức ở Mục 4.7 của đề bài và Bảng I của báo cáo. Chi
phí biên của từng lỗi, quy ra **số giây lái xe tương đương**:

| Bài thi | Sự kiện | Điểm | Giây tương đương |
|---|---|---:|---:|
| Smart City | Một biển báo không đọc được (N = 5) | 14.0 | **140 s** |
| Smart City | Một biển báo không đọc được (N = 10) | 7.0 | **70 s** |
| Smart City | Không dừng trước vạch khi đèn đỏ | 10.0 | 100 s |
| Smart City | **Vượt đèn đỏ** | — | **hủy cả lượt** |
| Speed Track | Lệch lane | 13.0 | 65 s |

Kết luận trực tiếp cho việc chỉnh tham số:

* Điểm thời gian chỉ đáng **0.1 điểm/giây**. Bỏ sót một biển báo đắt bằng
  **70–140 giây** chạy xe. → **Chạy chắc, đừng chạy nhanh.** `BASE_THROTTLE`
  mặc định để thấp (0.18) là có chủ ý.
* Vượt đèn đỏ = 0 điểm cả lượt. Nên mọi tình huống mơ hồ về đèn đỏ đều được
  giải quyết theo hướng **DỪNG** (xem Mục 4 dưới đây).
* Hai bài thưởng hai hành vi ngược nhau: Speed Track thưởng liều (lấy lượt tốt
  nhất trong 3), Smart City thưởng thận trọng. Đừng dùng chung một bộ tham số ga.

```bash
python3 -m smart_city.scoring          # in bảng trên + kiểm lại ví dụ của đề
```

### Một chỗ vênh trong đề bài

Mục 4.7 viết `Điểm biển báo = số biển đọc được * (Tổng số biển / 70)`. Thay
chính ví dụ ở Mục 8 của đề (đọc đủ biển → 70 điểm) vào công thức đó thì với
N = 5 ra **0.36 điểm**, không phải 70. Cách đọc duy nhất khớp cả hai ví dụ là
`số biển đọc được * (70 / tổng số biển)`. Code dùng cách đọc thứ hai; cách đọc
theo mặt chữ vẫn giữ lại ở `sign_score(..., literal=True)` để đối chiếu nếu BTC
làm rõ khác đi. Báo cáo cũng đã ghi nhận điểm vênh này (chú thích 1).

---

## 3. Biển cấm: hướng suy ra từ VỊ TRÍ, không phải từ hình vẽ

Xem lại các crop trong `data/train`: lớp `prohibition-sign` là biển **P.102
"Cấm đi ngược chiều"** — vòng tròn đỏ đặc, gạch ngang trắng, **không có mũi
tên**. Hệ quả: không thể đọc hướng bị cấm từ mặt biển.

Hướng bị cấm được suy ra từ **vị trí ngang của biển trong khung hình** — biển
gác lối ra nào thì đứng về phía lối ra đó (`prohibition.forbidden_direction`).
Đây chính là ý nghĩa của ký hiệu `P_L`, `P_R` trong báo cáo dù bộ nhận diện chỉ
có một lớp duy nhất.

**Đây là mắt xích yếu nhất của hệ thống và cần kiểm chứng trên sa bàn thật.**
Nếu bố trí biển trên sa bàn không tuân theo quy ước này, cách sửa tốt nhất là
gán nhãn lại bộ dữ liệu thành hai lớp riêng (`no-entry-left`, `no-entry-right`)
rồi train lại — khi đó chỉ cần sửa `DETECTION_CLASSES` và bảng
`MANDATORY_TO_COMMAND` trong `config.py`.

---

## 4. Đèn đỏ và biển cấm đều là hình tròn đỏ

Hai lớp này trông gần như hệt nhau khi ảnh mờ hoặc vật ở xa. Báo cáo xử lý bằng
luật `STOPPED_RED ⟺ R ∧ ¬(P_L ∨ P_R)`. Cài đặt ở đây siết chặt hơn một bậc:

Biển cấm chỉ chặn được đèn đỏ khi **hai bbox chồng nhau** (IoU ≥ 0.45, nên chắc
chắn là cùng một vật) **và** biển cấm tin cậy hơn ít nhất 0.05. Hai bbox rời
nhau nghĩa là hai vật thể khác nhau và đèn đỏ vẫn có hiệu lực; tin cậy ngang
nhau thì đèn đỏ thắng.

Lý do: chặn toàn cục theo đúng mặt chữ của báo cáo sẽ khiến một detection biển
cấm sai ở góc ảnh vô hiệu hoá một đèn đỏ thật ở giữa ảnh — và vượt đèn đỏ là
hủy cả lượt. Xem `prohibition.suppresses_red`.

Cùng lý do đó, ngưỡng tin cậy là **không đối xứng**: đèn đỏ 0.35, các lớp còn
lại 0.50 (báo cáo, Mục III-C).

---

## 5. Lọc thời gian bất đối xứng

Mục VII của báo cáo nêu một hạn chế: FSM không có bộ nhớ giữa các frame nên chỉ
cần một frame trượt là trạng thái đèn đỏ bị nhả; lọc thời gian sẽ khắc phục
được nhưng "phải trả giá bằng độ trễ quyết định".

Cái giá đó chỉ tồn tại nếu lọc **cả hai chiều**. Ở đây:

* **Vào** `STOPPED_RED`: 1 frame — tức thì, không thêm mili giây nào.
* **Rời** `STOPPED_RED`: cần 4 frame liên tiếp xác nhận **và** đã dừng tối
  thiểu 0.6 s.

Chiều nguy hiểm (bỏ sót đèn đỏ) giữ nguyên độ trễ; chiều an toàn (nhả sớm) được
lọc. Xem `RED_ENTER_FRAMES` / `RED_RELEASE_FRAMES` trong `config.py`.

---

## 6. Quy ước toạ độ — chỗ dễ sai nhất

Nhãn quỹ đạo được bấm trên **ảnh** (gốc trái-trên, y hướng **xuống**). Pure
Pursuit cần hệ **thân xe** (y hướng **ra trước**). Quy đổi nằm ở đúng một chỗ,
`lane_model.pixels_to_body()`:

```
x_body = 2 * (x_px / W) - 1      # ngang, phải là dương
y_body = 1 - (y_px / H)          # tới trước: đáy ảnh = 0, đỉnh ảnh = 1
```

Nếu bỏ qua bước này mà đưa thẳng toạ độ ảnh chuẩn hoá `[-1, 1]` vào bộ bám quỹ
đạo, thì một waypoint ở **xa** (gần đỉnh ảnh) có `y ≈ -1`, bị `max(0.01, y)`
kẹp về 0.01, và `atan2` biến một độ lệch ngang nhỏ thành **góc lái gần kịch cỡ**
— xe đánh lái hết cỡ đúng lúc đường đang thẳng nhất. Có test riêng cho chuyện
này: `test_naive_image_coords_would_lock_the_steering`.

Cả lúc huấn luyện lẫn lúc chạy đều phải dùng chung phép quy đổi này.

---

## 7. Bám làn bằng xử lý ảnh cổ điển

`lane_centre.py` — đường chính, **không cần một dòng dữ liệu huấn luyện nào**.

### Vì sao dùng kênh `a` của LAB

Đo trên 80 frame sa bàn thật trong `data/train/images`, so vùng ngay trước mũi
xe (chắc chắn là mặt đường) với hai góc trên ảnh (chắc chắn là hậu cảnh):

| Kênh | Tách biệt (d/σ) | Kết luận |
|---|---:|---|
| `L` (độ sáng) | **0.21** | vô dụng |
| `a` | **2.73** | tách rất tốt |
| `b` | 0.24 | vô dụng |

Thảm xanh-xám `a ≈ 131 ± 5`, sàn văn phòng ám hồng `a ≈ 148 ± 7`. Vì vậy module
này **hoàn toàn không đụng tới độ sáng** — nên nó miễn nhiễm với bóng đổ và vệt
phản chiếu đèn trần, thứ phá hỏng mọi ngưỡng theo độ sáng trong đúng cái phòng
này. Ngưỡng lấy **thích nghi** từ vùng trước mũi xe, nên tự bù theo ánh sáng và
vẫn chạy nếu sa bàn thi đấu có màu khác.

### Hai tầng "không đi được"

1. **Vạch cam = tường cứng.** Đặc trưng màu mạnh nhất trong cảnh (S ≥ 130 tách
   rất sạch; S ≥ 170 thì mất vạch). Ở độ phân giải làm việc 160×120 vạch chỉ dày
   1–2 px nên **bắt buộc phải giãn nở** — không giãn thì hành lang rò qua khe hở
   và tràn ra ngoài sa bàn.
2. **Lệch màu thảm = ra khỏi sa bàn.**

### Quét hành lang

Mỗi hàng quét dùng tổng tích luỹ của pixel bị chặn làm "số hiệu đoạn", nên tìm
hai mép chỉ còn là hai lần `searchsorted` — không có vòng lặp Python theo từng
pixel. Toàn bộ `analyse()` chạy **~1.6 ms**, đủ rẻ để chia ngân sách 300 ms với
bộ nhận diện.

Khi chỉ nhìn thấy **một** mép (rất hay gặp trên sa bàn này), tim khoảng trống
lệch hẳn ra ngoài đường, nên tim làn được dựng lại bằng cách lùi vào **nửa bề
rộng làn đã nhớ** từ những lúc thấy đủ hai mép. Bề rộng đo được trên dataset mẫu
rất ổn định: 0.40 với IQR 0.37–0.42.

### Rẽ ở giao lộ: lai vòng hở + vòng kín

Cần nói thẳng phần này. Lối rẽ chỉ lọt vào khung hình khi xe đã tới **rất sát**
giao lộ; ở thời điểm cần bắt đầu cua thì camera vẫn chưa thấy gì. Nên:

* **Thành phần vòng hở** (`TURN_LATERAL_OFFSET`) bảo đảm xe thực sự quay.
* **Thành phần vòng kín** tiếp quản ngay khi lối rẽ hiện ra, nhắm hẳn vào khoảng
  trống thật và thường kéo xe đi xa hơn mức tối thiểu vòng hở.

Đúng thành phần vòng hở này là thứ báo cáo (Mục I) thay bằng mô hình quỹ đạo có
điều kiện. Không có dữ liệu để huấn luyện mô hình đó thì không thể bỏ nó đi —
chỉ có thể thu nhỏ và đặt nó dưới sự kiểm soát của FSM.

**Thời điểm rẽ không do bộ bám làn tự đoán.** Đã thử hai cách tự dò giao lộ trên
200 frame sa bàn thật — hành lang nở rộng, và tỉ lệ bề rộng xa/gần — cả hai đều
**không phân biệt được** frame có vạch dừng với frame giữa đoạn đường (0.69 so
với 0.72). Ship một bộ dò như thế chỉ là trang trí, nên nó đã bị gỡ bỏ. Thay vào
đó `runner._turn_strength()` quyết định từ hai tín hiệu đã kiểm chứng độc lập:
FSM đã chốt lệnh từ biển báo (19 test), và vạch dừng cho biết đã tới giao lộ.
Vạch dừng chỉ **làm mạnh thêm** chứ không phải điều kiện bắt buộc — không có
vạch thì xe vẫn rẽ, chỉ vào cua sớm và thoải hơn.

### Không thấy đường thì chạy chậm lại

`confidence` đếm số dải quét thấy **mép đường thật**, không phải số dải tìm
được: một dải mà cả hai mép đều là rìa ảnh nghĩa là xe đang nhìn ra khoảng trống
không có đường. Dưới `LANE_CONFIDENCE_MIN`, runner giảm ga thay vì lái mù.

### Hiệu chỉnh

```bash
python3 -m smart_city.lane_centre <thư_mục_ảnh> --montage /tmp/lane.png
```

Chọn `colour_k` / `wall_dilate` cho **độ tin cậy cao** và **IQR bề rộng nhỏ**.

### (Tuỳ chọn) Mô hình quỹ đạo có điều kiện

`lane_model.py` giữ nguyên kiến trúc trong báo cáo (ResNet-18 → 512, lệnh → R³²,
nối lại → 544 → 256 → 10, opset 11) cùng phép thử **command-efficacy** ở Mục IV.
Đặt `models/lane_conditioned.onnx` vào chỗ là `waypoints.build_waypoint_source()`
tự phát hiện và dùng thay.

Dữ liệu để train lấy từ chính `data/lane_following/{free,blocked}` — 481 frame
camera thật của sa bàn, đã đúng 224×224 — gán nhãn lại bằng `label_lane.py`
(quy trình đầy đủ và ba cái bẫy ở Mục A4 của `HUONG_DAN_SMART_CITY.md`). Điểm
quan trọng nhất: **ảnh `blocked` mới là nhóm chứa frame giao lộ**, và ảnh giao
lộ phải mang từ hai nhãn lệnh trở lên, nếu không thì 32 chiều lệnh bị 512 chiều
thị giác lấn át và xe đi thẳng qua ngã ba.

## 8. Vạch dừng cần hiệu chỉnh trên sa bàn thật

`stop_line.py` dùng ba đặc trưng, tất cả đều đo từ ảnh sa bàn thật trong
`data/train`:

* **độ phủ** — dải vạch sang đường phủ 21–33% chiều rộng ảnh (vì là nét đứt);
* **độ trải ngang** — 91–97%, đây mới là đặc trưng phân biệt;
* **tương phản cục bộ** — vạch sáng trên nền đường tối; hàng ngay trên và dưới
  phải tối hơn hẳn. Đây là bộ lọc chống báo động giả mạnh nhất.

Đề bài (Mục 7) nói rõ dataset mẫu **không giống sa bàn thi đấu**, nên ngưỡng mặc
định chỉ là điểm khởi đầu. Quay một đoạn xe tiến vào giao lộ trên sa bàn thật,
tách frame rồi chạy:

```bash
python3 -m smart_city.stop_line <thư_mục_ảnh> --montage /tmp/stopline.png
```

Chọn bộ tham số cho tỉ lệ phát hiện **cao** ở frame gần vạch và **thấp** ở frame
giữa đoạn đường.

Vạch dừng **không** phải thành phần an toàn: FSM dừng khi thấy đèn đỏ bất kể có
tìm thấy vạch hay không. Vạch chỉ dùng để ghi nhận lỗi −10 điểm "không dừng
trước vạch" vào log, phục vụ tự ước lượng điểm và đối chất khi tranh chấp.

Tương tự, `lane_centre.OrangeLaneTracker.calibrate()` in thống kê HSV của vạch
biên cam để chỉnh ngưỡng theo ánh sáng sa bàn thật (mặc định đo được: S ≥ 130
tách vạch rất sạch, S ≥ 170 thì mất vạch).

---

## 9. Log

`run_logger.py` ghi đủ tám cột đề bài yêu cầu (Mục 7) — `timestamp`, `fps`,
`sign`, `confidence`, `decision`, `latency_ms`, `control_output`, `event` — rồi
mới tới phần đo bổ sung: tách thời gian từng tầng theo phương trình (3) của báo
cáo và độ trễ đầu-cuối theo phương trình (4).

Mỗi lượt sinh ba file trong `notebooks/logs/`:

| File | Nội dung |
|---|---|
| `smartcity_<t>.csv` | một dòng mỗi chu kỳ điều khiển |
| `smartcity_<t>_events.csv` | các sự kiện rời rạc, mốc thời gian thực |
| `smartcity_<t>_summary.csv` | thống kê + điểm ước lượng |

Thống kê dùng **phân vị 99**, không dùng trung bình: 300 ms là một *cận trên*,
nên độ trễ trung bình đạt mà đuôi phân phối vượt ngưỡng thì vẫn là vi phạm.

Ràng buộc thật sự phải thoả là phương trình (4), `T_e2e ≤ 2·T_loop + T_exp`,
không phải `T_loop`: một biển báo xuất hiện ngay sau khi frame vừa được lấy sẽ
phải chờ hết chu kỳ đang chạy rồi mới tới lượt chu kỳ của nó. Với ngân sách
300 ms, `T_loop` phải ở dưới khoảng **142 ms**.

Chấm lại một lượt từ log:

```python
from smart_city import run_logger, scoring
rows = run_logger.load_run('logs/smartcity_....csv')
print(scoring.score_from_log(rows, num_signs=5))
```

---

## 10. Các file

| File | Vai trò |
|---|---|
| `config.py` | Toàn bộ hằng số: ngưỡng, hệ số điều khiển, tham số chấm điểm |
| `camera.py` | Nguồn ảnh "frame mới nhất" (`queue_size=1` + mutex không chặn) |
| `onnx_engine.py` | TensorRT FP16 → CUDA → CPU, đa đầu vào, có warmup |
| `detector.py` | YOLOv8 6 lớp: letterbox, giải mã vector hoá, ngưỡng theo lớp |
| `prohibition.py` | Hướng bị cấm; khử nhầm đèn đỏ / biển cấm |
| `stop_line.py` | Dò vạch dừng bằng CV cổ điển + công cụ hiệu chỉnh |
| `fsm.py` | Máy trạng thái luật giao thông, chốt lệnh tuyến đường |
| `lane_model.py` | (Tuỳ chọn) ResNet-18 có điều kiện: model, dataset, train, xuất ONNX |
| `label_lane.py` | (Tuỳ chọn) Gán nhãn 5 waypoint trên ảnh `data/lane_following` |
| `waypoints.py` | Chọn nguồn waypoint (CV cổ điển / mô hình) |
| `lane_centre.py` | **Bám làn bằng CV cổ điển — đường chính** + công cụ hiệu chỉnh |
| `pure_pursuit.py` | Bám quỹ đạo, phương trình (7) của báo cáo |
| `runner.py` | Vòng thực thi, đo thời gian, chấp hành, vẽ debug |
| `run_logger.py` | Ghi CSV theo Mục 7 của đề bài |
| `scoring.py` | Mô hình điểm + Bảng I + chấm lại từ log |

Kiểm thử: `python -m pytest tests/test_smart_city.py -q` (93 test, chạy được
trên PC — không cần ROS, Jetson hay torch). Nhóm cuối cho `models/best.onnx`
chạy trên ảnh có nhãn thật trong `data/train`.

### Các file cũ

`traffic_fsm.py`, `decision.py`, `processor.py`, `camera_steam.py`,
`controller.py` được **giữ nguyên** để các notebook cũ không hỏng, nhưng đã bị
thay thế:

| Cũ | Mới | Vì sao |
|---|---|---|
| `processor.YOLOProcessor` | `detector.SignDetector` | Bản cũ lặp Python qua đủ 8400 anchor mỗi frame (~80–150 ms trên Nano), resize méo ảnh thay vì letterbox, và dùng một ngưỡng chung cho mọi lớp |
| `traffic_fsm.TrafficFSM` | `fsm.SmartCityFSM` | Bản cũ đọc `det['bbox']` trong khi processor sinh ra `det['box']`, nên bộ lọc không gian **không bao giờ chạy** |
| `decision.IntersectionDecisionMaker` | `fsm` + `pure_pursuit` | Bản cũ rẽ bằng lệnh mở theo thời gian (`turn_left(duration=1.2)`) — chính cách làm mà báo cáo thay bằng quỹ đạo có điều kiện |
| `camera_steam.CameraStream` | `camera.LatestFrameCamera` | Bản cũ không có mutex không chặn nên callback chậm vẫn dồn frame |

Ngoài ra `smart_city.ipynb` gọi `RoadProcessor(img_size=(160,160))` trong khi
`best_model_mobilenet.onnx` nhận đầu vào 224×224 — sai kích thước, sẽ lỗi lúc
chạy. Đường ống mới đọc kích thước thẳng từ graph ONNX nên không mắc lại lỗi này.
