# Smart City — Hướng dẫn việc còn lại & cách chạy

Tài liệu vận hành cho bài 2 (Smart City), Jetson AI Racer Challenge 2026.

* **Phần A** — việc còn phải làm, theo thứ tự ưu tiên.
* **Phần B** — quy trình chạy khi đã setup xong (checklist ngày thi).
* **Phần C** — tra cứu nhanh: tham số, lệnh, xử lý sự cố.

Chi tiết kỹ thuật (vì sao thiết kế như vậy) nằm ở
[`notebooks/smart_city/README.md`](notebooks/smart_city/README.md).

---

## Trạng thái hiện tại

| Thành phần | Trạng thái |
|---|---|
| Nhận diện biển báo / đèn (`models/best.onnx`) | ✅ Có, đã kiểm trên ảnh có nhãn |
| FSM luật giao thông, đèn đỏ, biển cấm | ✅ Xong, 19 test |
| Pure Pursuit + chấp hành | ✅ Xong, 8 test |
| Ghi log theo Mục 7 đề bài | ✅ Xong |
| Mô hình chấm điểm | ✅ Xong, khớp cả 2 ví dụ của đề |
| ROS node + launch + notebook | ✅ Xong |
| Toàn bộ kiểm thử | ✅ 93 test, chạy được trên PC |
| **Bám làn bằng xử lý ảnh cổ điển** | ✅ Xong, 13 test — **không cần dữ liệu** |
| Hiệu chỉnh bám làn trên sa bàn thật | ⚠️ Ngưỡng đo từ dataset mẫu, phải chỉnh lại |
| Hiệu chỉnh vạch dừng trên sa bàn thật | ⚠️ Dùng ngưỡng đo từ dataset mẫu |
| Kiểm chứng quy ước biển cấm | ⚠️ Chưa xác nhận trên sa bàn thật |
| Đo độ trễ thật trên Jetson | ⚠️ Mới đo trên PC |
| Mô hình quỹ đạo `lane_conditioned.onnx` | ⬜ Tuỳ chọn — chỉ khi về sau có dữ liệu |

Hệ thống **chạy đủ để thi ngay bây giờ**. Không còn hạng mục nào chặn đường.
Việc còn lại đều là **hiệu chỉnh trên sa bàn thật**, không phải viết thêm mã.

---

# PHẦN A — Việc còn phải làm

## A1. Hiệu chỉnh bám làn trên sa bàn thật ⭐ ƯU TIÊN CAO NHẤT — ~30 phút

Bám làn dùng **xử lý ảnh cổ điển, không cần dữ liệu huấn luyện**. Nhưng ngưỡng
màu mặc định được đo trên dataset mẫu, mà đề bài (Mục 7) đã nói rõ là không
giống sa bàn thi đấu — nên **bắt buộc phải chỉnh lại**.

### Nguyên lý (để biết chỉnh cái gì)

Đo trên 80 frame sa bàn thật: mặt thảm và sàn văn phòng **không tách được bằng
độ sáng** (d/σ = 0.21 — vô dụng), nhưng tách rất tốt bằng **kênh `a` của LAB**
(d/σ = 2.73). Vì vậy bộ bám làn làm việc trên kênh `a`, hoàn toàn không đụng tới
độ sáng — nên nó miễn nhiễm với bóng đổ và vệt phản chiếu đèn trần.

Vùng "không đi được" gồm hai tầng:

1. **Vạch cam = tường cứng.** Đây là đặc trưng mạnh nhất trong cảnh.
2. **Lệch màu thảm = ra khỏi sa bàn.** Ngưỡng lấy thích nghi từ vùng ngay trước
   mũi xe, nên tự bù theo ánh sáng phòng.

### Các bước

```bash
# 1. Chụp ~150 frame lái tay quanh sa bàn thật (xem A1.1 bên dưới)
# 2. Quét tham số:
cd notebooks
python3 -m smart_city.lane_centre <thư_mục_ảnh> --montage /tmp/lane.png
```

Bảng in ra có ba cột cần nhìn:

| Cột | Ý nghĩa | Cần gì |
|---|---|---|
| `tin cậy` | tỉ lệ dải quét thấy mép đường thật | **càng cao càng tốt**, < 0.5 là hỏng |
| `bề rộng` | bề rộng làn đo được | chỉ cần hợp lý |
| `IQR` | độ dao động của bề rộng | **càng nhỏ càng tốt** |

Chọn dòng `colour_k` / `wall_dilate` cho tin cậy cao và IQR nhỏ, rồi sửa mặc
định trong `smart_city/lane_centre.py`. **Mở `/tmp/lane.png` nhìn bằng mắt**:
chấm xanh phải nằm giữa lòng đường, vạch cam phải chặn được hành lang.

Trên dataset mẫu đo được: tin cậy 1.00, bề rộng 0.40, IQR 0.088.

### A1.1. Cách chụp ảnh sa bàn

Bật camera, chạy đoạn dưới trong notebook trên Nano, đồng thời lái tay xe quanh
sa bàn (giữ ở **640×480**, đừng resize):

```python
import os, time, cv2, rospy
from smart_city.camera import LatestFrameCamera

OUT = 'board_frames'
os.makedirs(OUT, exist_ok=True)
cam = LatestFrameCamera()
n = 0
try:
    while not rospy.is_shutdown():
        frame, _ = cam.get_frame()
        if frame is not None:
            cv2.imwrite('%s/img_%05d.jpg' % (OUT, n), frame)
            n += 1
        time.sleep(0.2)
except KeyboardInterrupt:
    pass
finally:
    cam.close(); print('đã lưu', n, 'ảnh')
```

Chụp đủ: đoạn thẳng, đoạn cong, tiến vào giao lộ, xe lệch sang mép đường, và
mọi điều kiện đèn trong phòng. Cùng bộ ảnh này dùng luôn cho A3 (vạch dừng).

### A1.2. Chỉnh độ gắt khi rẽ

Rẽ ở giao lộ là **lai vòng hở + vòng kín**, và cần biết vì sao: lối rẽ chỉ lọt
vào khung hình khi xe đã tới rất sát, nên ở thời điểm cần bắt đầu cua camera vẫn
chưa thấy gì. Vì vậy vẫn phải có một độ lệch ngang cố định bảo đảm xe thực sự
quay; ngay khi lối rẽ hiện ra thì phần vòng kín tiếp quản và nhắm vào khoảng
trống thật.

Chỉnh `TURN_LATERAL_OFFSET` trong `config.py` (mặc định 0.45):

| Hiện tượng | Chỉnh |
|---|---|
| Xe cua chưa đủ gắt, chạy quá lối rẽ | **tăng** 0.45 → 0.55 |
| Xe cắt cua, ăn vào mép trong | **giảm** 0.45 → 0.35 |
| Xe bắt đầu cua quá sớm | giảm `TURN_STRENGTH_ON_COMMAND` (0.55 → 0.4) |
| Xe bắt đầu cua quá muộn | tăng `TURN_STRENGTH_ON_COMMAND` |
| Xe cua rồi không thẳng lại được | giảm `COMMAND_HOLD_S` (2.5 → 2.0) |

## A2. Train lại bộ nhận diện trên sa bàn thật ⭐ NÊN LÀM

Đề bài (Mục 7) nói thẳng: *"khi vào vòng thi chính thức, các đội buộc phải tự tạo
do dataset được cung cấp sẽ không hoàn toàn giống với sa bàn thực tế"*.

Bỏ sót một biển báo đắt **70–140 giây** chạy xe — đây là khoản đầu tư có lời
nhất sau A1.

1. Chụp 300–600 ảnh có biển báo/đèn trên sa bàn thật (dùng lại script A1.1,
   nhưng lưu ở **640×480**, không resize).
2. Gán nhãn bbox (Roboflow / LabelImg), giữ **đúng thứ tự 6 lớp**:
   `green-light, left-turn-sign, prohibition-sign, red-light, right-turn-sign,
   straight-ahead-sign`.
3. Train theo `notebooks/TrafficSignModel.ipynb` (đã có sẵn quy trình), rồi:
   ```python
   model.export(format='onnx', imgsz=[640, 640], simplify=True, opset=12)
   ```
4. Thay `models/best.onnx`, **xoá `notebooks/trt_cache/`** (engine cũ không còn
   khớp), rồi chạy `roslaunch jetracer smart_city.launch dry_run:=true`
   một lần để build engine mới.

> Nếu train được thêm hai lớp riêng cho biển cấm (`no-entry-left`,
> `no-entry-right`) thì nên làm — sẽ gỡ được điểm yếu ở A5.

Đổi kích thước ảnh lúc export (ví dụ 640 → 416 cho nhanh gấp đôi) **không cần
sửa code**: bộ nhận diện tự đọc kích thước từ graph ONNX.

## A3. Hiệu chỉnh vạch dừng — ~20 phút

```bash
# 1. Quay/chụp ~100 frame xe tiến vào giao lộ trên sa bàn thật (dùng script A1.1)
# 2. Quét tham số:
cd notebooks
python3 -m smart_city.stop_line <thư_mục_ảnh> --montage /tmp/stopline.png
```

Chọn cặp `min_spread` / `min_contrast` cho tỉ lệ phát hiện **cao** ở frame gần
vạch và **thấp** ở frame giữa đoạn đường, rồi sửa mặc định trong
`smart_city/stop_line.py`. Mở `/tmp/stopline.png` để nhìn bằng mắt.

Ưu tiên thấp: vạch dừng **không** phải thành phần an toàn — FSM dừng khi thấy
đèn đỏ bất kể có tìm thấy vạch hay không. Vạch chỉ dùng để ghi nhận lỗi −10 điểm
vào log phục vụ tự chấm và đối chất.

## A4. (Tuỳ chọn) Huấn luyện mô hình quỹ đạo từ `data/lane_following`

Bám làn cổ điển đã đủ để thi — **đừng bỏ nó đi trước khi mô hình chạy tốt hơn
trên sa bàn thật**. Nhưng 481 ảnh trong `data/lane_following/{free,blocked}` là
frame camera thật của sa bàn và đã ở đúng 224×224, nên gán nhãn lại được ngay.

Nhãn `free`/`blocked` cũ (phân loại né vật cản kiểu JetBot) **không dùng tới** —
gán nhãn lại từ đầu bằng 5 waypoint cho từng lệnh.

```bash
cd notebooks

# 1. Gom ảnh ra thư mục làm việc (không đụng vào data gốc)
python3 -m smart_city.label_lane prepare

# 2. Gán nhãn (--prelabel mồi sẵn waypoint bằng bộ bám làn cổ điển)
python3 -m smart_city.label_lane label ../data/lane_waypoints --prelabel

# 3. Kiểm nhãn TRƯỚC khi train
python3 -m smart_city.label_lane stats ../data/lane_waypoints \
        --montage /tmp/labels.png

# 4. Train + xuất ONNX
python3 -m smart_city.lane_model ../data/lane_waypoints \
        --epochs 60 --freeze --onnx ../models/lane_conditioned.onnx
```

### Ba cái bẫy, theo thứ tự dễ mắc

**1. `blocked` mới là chỗ chứa frame giao lộ.** Ảnh `free` gần như toàn đoạn
thẳng nên chỉ sinh được nhãn `STRAIGHT`. Ảnh `blocked` là xe đang nhìn vào mép
sa bàn, đường cụt hoặc ngã ba — đúng những frame mà `LEFT` và `RIGHT` cho hai
quỹ đạo khác nhau. Bỏ `blocked` đi là vứt mất toàn bộ tín hiệu điều kiện hoá.

**2. Ảnh giao lộ phải gán NHIỀU lệnh.** Cùng một ảnh, bấm nhãn cho cả `LEFT` lẫn
`RIGHT` (bấm `1`/`3` để đổi lệnh rồi bấm lại 5 điểm). `stats` in ra dòng
`Ảnh có >=2 lệnh` — dưới 30 thì mô hình gần như chắc chắn bỏ qua lệnh và xe sẽ
phi thẳng qua ngã ba.

**3. Đừng bấm `n` nhận hết gợi ý.** `--prelabel` mồi waypoint bằng chính
`lane_centre.py`. Nhận hết mà không nhìn thì mô hình chỉ học lại đúng bộ bám làn
cổ điển và **không thể tốt hơn nó** — công gán nhãn coi như bỏ. Giá trị nằm ở
những frame bạn phải sửa. Gợi ý được vẽ **màu cam** và phím `n` cố ý **không**
lưu gợi ý chưa xác nhận; muốn nhận thì bấm `s`.

`--freeze` khoá backbone tới `layer3`. Với vài trăm ảnh chụp trong đúng một căn
phòng, 11 triệu tham số sẽ học thuộc nền cảnh chứ không học hình dạng làn — và
val loss đẹp không phát hiện ra, vì tập val cũng chụp cùng chỗ.

Cuối quá trình train sẽ in chỉ số **command-efficacy**. Dưới 0.05 nghĩa là mô
hình bỏ qua lệnh tuyến đường — sai số waypoint trung bình không nhìn thấy được
chế độ hỏng này, nó chỉ lộ ra khi xe phi thẳng qua giao lộ giữa lượt thi.

Chỉ cần đặt file `.onnx` vào `models/`, hệ thống tự phát hiện và dùng thay cho
bám làn cổ điển. Muốn quay lại bám làn cổ điển thì đổi tên file đi là xong.

> **⚠️ torch ≥ 2.9** xuất ONNX bằng bộ xuất dynamo và bước hạ opset có thể hỏng
> âm thầm, để lại file opset 18 trong khi JetPack chỉ đọc tới ~13. Code đã ép
> `dynamo=False` và kiểm tra lại opset sau khi xuất.

## A5. Kiểm chứng quy ước biển cấm ⚠️ MẮT XÍCH YẾU NHẤT — ~15 phút

Biển cấm trong bộ dữ liệu là **P.102 "Cấm đi ngược chiều"** (vòng tròn đỏ, gạch
ngang trắng) — **trên mặt biển không có mũi tên**, nên không thể đọc hướng bị cấm
từ hình vẽ. Code suy hướng từ **vị trí biển trong khung hình**: biển nằm bên trái
ảnh ⇒ cấm rẽ trái, bên phải ⇒ cấm rẽ phải, ở giữa ⇒ cấm đi thẳng.

**Phải kiểm chứng trên sa bàn thật:** đặt xe trước một giao lộ có biển cấm, chạy
notebook `smart_city_run.ipynb` mục 3, và xác nhận dòng
`prohibition_applied` trong log ghi đúng hướng thực tế bị cấm.

Nếu sai: hoặc train hai lớp riêng (A2), hoặc chỉnh
`PROHIBITION_CENTER_BAND` trong `config.py`.

## A6. Đo độ trễ thật trên Jetson — ~15 phút

Đề bài Mục 4.9 yêu cầu ≤ 300 ms. Ràng buộc thật là
`T_e2e = 2·T_loop + T_exp ≤ 300 ms`, tức **`T_loop` phải dưới ~142 ms**.

```bash
cd notebooks
python3 run_smart_city.py --dry-run --signs 5
# lái tay quanh sa bàn 2 phút, Ctrl+C, đọc dòng cuối:
#   độ trễ đầu-cuối  : p99 xxx ms / ngân sách 300 ms  -> ĐẠT / VƯỢT NGƯỠNG
```

Nếu **VƯỢT NGƯỠNG**, theo thứ tự:

1. Export lại bộ nhận diện ở `imgsz=416` thay vì 640 (nhanh ~2×).
2. Xác nhận provider là `TensorrtExecutionProvider` (in ra lúc khởi động). Nếu
   đang là `CPUExecutionProvider` thì TensorRT chưa hoạt động — xem C4.
3. Tắt quạt/tản nhiệt kém sẽ khiến Nano hạ xung; bật quạt.
4. Giảm `roi_top` của vạch dừng (bớt vùng xử lý CV).

## A7. Tinh chỉnh ga và lookahead — ~30 phút

```bash
python3 run_smart_city.py --throttle 0.15 --lookahead 0.45 --signs 5
```

| Hiện tượng | Chỉnh |
|---|---|
| Xe lắc đuôi trên đường thẳng | `--lookahead` **tăng** (0.45 → 0.6) |
| Xe cắt cua, ăn vào mép đường | `--lookahead` **giảm** (0.45 → 0.35) |
| Rẽ chưa đủ gắt ở giao lộ | `--lookahead` giảm + `--throttle` giảm |
| Xe không lăn bánh, chỉ rung | `--throttle` tăng dần từng 0.02 |
| Xe chạy quá nhanh, bỏ sót biển | `--throttle` **giảm** |

> **Đừng tăng ga để ăn điểm thời gian.** Điểm thời gian đáng 0.1 điểm/giây, một
> biển báo bỏ sót đáng 70–140 giây. Chạy chắc luôn thắng chạy nhanh ở bài này —
> ngược hẳn với Speed Track.

## A8. Hai câu nên hỏi BTC

1. **Công thức điểm biển báo.** Mục 4.7 viết `n × (Tổng số biển / 70)`. Thay
   chính ví dụ Mục 8 vào (đọc đủ biển ⇒ 70 điểm) thì với N = 5 ra **0.36 điểm**.
   Cách đọc khớp được cả hai ví dụ là `n × (70 / Tổng số biển)`. Code đang dùng
   cách thứ hai.
2. **Đèn giao thông có được tính vào "số biển báo đọc được" không?** Mục 4.4
   tách "nhận diện biển báo" và "tuân thủ đèn" thành hai nhiệm vụ riêng, nên code
   mặc định **không** đếm đèn. Nếu BTC xác nhận có tính, đặt
   `COUNT_LIGHTS_AS_SIGNS = True` trong `config.py`.

Hỏi thêm: **tổng số biển báo N trên sa bàn** — cần con số này để ước lượng điểm
(`--signs N`).

---

# PHẦN B — Chạy khi đã setup xong

## B0. Cài đặt lần đầu trên Nano

```bash
cd ~/catkin_ws/src/jetracer
chmod +x scripts/smart_city_node.py notebooks/run_smart_city.py
cd ~/catkin_ws && catkin_make && source devel/setup.bash

# Kiểm tra toàn bộ (79 test, không cần xe)
cd ~/catkin_ws/src/jetracer && python3 tests/test_smart_city.py
```

## B1. Checklist trước ngày thi

| ☐ | Việc | Lệnh / cách kiểm |
|---|---|---|
| ☐ | Bám làn đã hiệu chỉnh trên sa bàn thật | Xem A1, tin cậy ≥ 0.8 |
| ☐ | Độ gắt khi rẽ đã chỉnh | Xem A1.2, chạy thử một giao lộ mỗi hướng |
| ☐ | **Build sẵn TensorRT engine** | `roslaunch jetracer smart_city.launch dry_run:=true` |
| ☐ | `trt_cache/` có file `.engine` | `ls notebooks/trt_cache/` |
| ☐ | Toàn bộ test pass | `python3 tests/test_smart_city.py` |
| ☐ | Độ trễ p99 ≤ 300 ms | Xem A6 |
| ☐ | Biết tổng số biển N | Hỏi BTC |
| ☐ | Pin đầy | Ga phụ thuộc điện áp, pin yếu → xe chạy chậm hơn |
| ☐ | Thẻ nhớ còn chỗ trống cho log | `df -h` |

> **Bước quan trọng nhất là build sẵn engine.** Lần build TensorRT đầu tiên mất
> vài phút. Nếu để nó xảy ra trong lượt thi, xe sẽ đứng hình khi đồng hồ đã chạy.
> Engine cache mất hiệu lực khi **đổi mô hình** hoặc **đổi kích thước ảnh** —
> build lại mỗi khi thay `.onnx`.

## B2. Chuẩn bị 10 phút trước giờ thi

```bash
# Terminal 1 — camera + node, CHƯA xuất phát
cd ~/catkin_ws && source devel/setup.bash
roslaunch jetracer smart_city.launch signs:=5 throttle:=0.18
```

Chờ tới khi thấy đủ ba dòng:

```
[ONNXEngine] provider = TensorrtExecutionProvider     ← phải là TensorRT
[waypoints] bám làn bằng xử lý ảnh cổ điển (không cần dữ liệu).
[smart_city] đang chờ: rostopic pub -1 /smart_city/start ...
```

```bash
# Terminal 2 — theo dõi
rostopic echo /smart_city/status
```

Đặt xe vào vùng xuất phát. Xe **sẽ không di chuyển** cho tới khi nhận hiệu lệnh.

## B3. Xuất phát

Ngay khi BTC ra hiệu lệnh:

```bash
rostopic pub -1 /smart_city/start std_msgs/Bool "data: true"
```

Nên chuẩn bị sẵn lệnh này trong terminal (gõ trước, chỉ chờ Enter).

Đồng hồ tính điểm bắt đầu **đúng lúc gõ lệnh**, nên đừng gõ sớm.

## B4. Trong lúc chạy

`/smart_city/status` phát mỗi chu kỳ:

```
DRIVING|cmd=STRAIGHT|steer=-0.08|thr=0.17|fps=18.2|e2e=142ms|signs=3|t=47s
```

| Trường | Bình thường | Bất thường ⇒ |
|---|---|---|
| trạng thái | `DRIVING` / `STOPPED_RED` | `WAIT_START` = chưa nhận hiệu lệnh |
| `e2e` | < 300 | > 300 = vi phạm Mục 4.9, ghi nhận để giải trình |
| `fps` | > 7 | tụt dần = Nano quá nhiệt |
| `signs` | tăng dần | đứng yên khi qua biển = không nhận được biển |

## B5. Kết thúc lượt

`Ctrl+C` ở Terminal 1. Node tự cắt ga, đóng log và in:

```
[smart_city] biển đọc được 4, thời gian 96.0 s
[smart_city] độ trễ đầu-cuối p99 138.4 ms / 300 ms
[smart_city] log: .../logs/smartcity_20260906_143012.csv
```

Xe cũng tự dừng khi hết 300 giây.

## B6. Chấm lại điểm sau lượt chạy

```bash
cd notebooks && python3 -c "
from smart_city import run_logger, scoring
rows = run_logger.load_run('logs/smartcity_20260906_143012.csv')
print(scoring.score_from_log(rows, num_signs=5))
"
```

Xem chuỗi quyết định (dùng khi tranh chấp điểm — đề bài Mục 6 cho 5 phút khiếu
nại sau khi công bố):

```bash
cat logs/smartcity_20260906_143012_events.csv
```

**Giữa hai lượt:** không cần khởi động lại node. Nhưng lượt sau cần FSM sạch:

```python
runner.fsm.reset(); runner.tracker.reset(); runner.start()
```

Đơn giản và chắc chắn hơn: `Ctrl+C` rồi `roslaunch` lại (engine đã có cache nên
khởi động lại chỉ mất vài giây). Log lượt trước vẫn được giữ nguyên.

---

# PHẦN C — Tra cứu nhanh

## C1. Tham số hay chỉnh (`notebooks/smart_city/config.py`)

| Tham số | Mặc định | Chỉnh khi |
|---|---|---|
| `BASE_THROTTLE` | 0.18 | Xe quá nhanh/chậm |
| `LOOKAHEAD` | 0.45 | Lắc đuôi (tăng) / cắt cua (giảm) |
| `TURN_LATERAL_OFFSET` | 0.45 | Cua chưa đủ gắt (tăng) / cắt cua (giảm) |
| `TURN_STRENGTH_ON_COMMAND` | 0.55 | Vào cua quá sớm (giảm) / quá muộn (tăng) |
| `LaneFollower(colour_k=)` | 2.2 | Hành lang rò ra ngoài đường (giảm) |
| `LaneFollower(wall_dilate=)` | 1 | Vạch cam mảnh, hành lang tràn qua (tăng) |
| `CLASS_CONF_THRESHOLDS['red-light']` | 0.35 | Bỏ sót đèn đỏ (giảm) / dừng oan (tăng) |
| `DEFAULT_CONF_THRESHOLD` | 0.50 | Bỏ sót biển (giảm) / nhận nhầm (tăng) |
| `MIN_AREA_NORM` | 0.0025 | Nhận biển quá xa (tăng) / quá muộn (giảm) |
| `RED_RELEASE_FRAMES` | 4 | Đi tiếp quá chậm sau đèn xanh (giảm) |
| `COMMAND_HOLD_S` | 2.5 | Xe đổi ý giữa giao lộ (tăng) |
| `PROHIBITION_CENTER_BAND` | 0.12 | Biển cấm bị suy sai hướng (A5) |
| `TRT_WORKSPACE_BYTES` | 1 GiB | Build engine bị OOM → hạ 512 MB |
| `COUNT_LIGHTS_AS_SIGNS` | False | BTC xác nhận đèn cũng tính điểm |

## C2. Lệnh hay dùng

```bash
# Bảng chi phí từng lỗi (quy ra giây lái xe)
cd notebooks && python3 -m smart_city.scoring

# Toàn bộ test
cd .. && python3 tests/test_smart_city.py

# Chạy khô trên xe (nạp mô hình, không cấp điện motor)
cd notebooks && python3 run_smart_city.py --dry-run

# Chạy thử trên PC, không cần ROS/xe, ghi video có chú thích
python3 run_smart_city.py --images ../data/train/images --limit 200 \
        --cpu --auto-start --record /tmp/test.avi

# Hiệu chỉnh bám làn (QUAN TRỌNG NHẤT)
python3 -m smart_city.lane_centre <thư_mục_ảnh> --montage /tmp/lane.png

# Hiệu chỉnh vạch dừng
python3 -m smart_city.stop_line <thư_mục_ảnh> --montage /tmp/stopline.png

# Gán nhãn quỹ đạo từ data/lane_following (trên PC, xem A4)
python3 -m smart_city.label_lane prepare
python3 -m smart_city.label_lane label ../data/lane_waypoints --prelabel
python3 -m smart_city.label_lane stats ../data/lane_waypoints --montage /tmp/labels.png

# Huấn luyện mô hình quỹ đạo (trên PC)
python3 -m smart_city.lane_model ../data/lane_waypoints --epochs 60 --freeze \
        --onnx ../models/lane_conditioned.onnx
```

## C3. Ba luật quyết định mọi thứ

1. **Vượt đèn đỏ = hủy cả lượt** (0 điểm). Mọi tình huống mơ hồ về đèn đỏ đều
   được giải quyết theo hướng DỪNG.
2. **Một biển báo bỏ sót = 70–140 giây lái xe.** Chạy chắc, đừng chạy nhanh.
3. **Đi sai lộ trình = kết thúc lượt**, nhưng vẫn được tính điểm tới biển báo
   đúng xa vạch xuất phát nhất. Rẽ sai không mất hết — đâm vào đèn đỏ thì mất.

## C4. Xử lý sự cố

| Triệu chứng | Nguyên nhân | Xử lý |
|---|---|---|
| Xe lượn hoặc bám lệch mép đường | Ngưỡng màu chưa hợp sa bàn | Làm A1 |
| Xe chạy chậm bất thường, `lan` thấp | Không thấy mép đường | Làm A1; kiểm góc camera |
| `provider = CPUExecutionProvider` | TensorRT/CUDA không nạp được | Kiểm `onnxruntime-gpu` đã cài; xoá `trt_cache/` build lại |
| Frame đầu treo vài phút | Đang build engine TensorRT | Bình thường lần đầu — **phải build trước giờ thi** |
| Xe không nhúc nhích | Chưa nhận hiệu lệnh xuất phát | `rostopic pub -1 /smart_city/start std_msgs/Bool "data: true"` |
| Trạng thái kẹt `STOPPED_RED` | Vật đỏ trong cảnh bị nhận nhầm đèn đỏ | Log sẽ có `red_wait_timeout` sau 10 s; đề bài Mục 6 cho xin restart |
| Xe đánh lái hết cỡ trên đường thẳng | Quy ước toạ độ waypoint sai | Kiểm nhãn dùng đúng `pixels_to_body` (README mục 6) |
| Xe đi thẳng qua giao lộ dù có biển rẽ | Độ gắt khi rẽ quá nhỏ | Tăng `TURN_LATERAL_OFFSET` (A1.2) |
| `signs` không tăng khi qua biển | Biển bị lọc vì quá nhỏ/sát mép | Giảm `MIN_AREA_NORM`, nới `ROI_X_MIN/MAX` |
| FPS tụt dần trong lượt chạy | Nano quá nhiệt, hạ xung | Bật quạt, để xe nguội giữa các lượt |
| Nạp `.onnx` lỗi opset | Xuất bằng bộ xuất dynamo | Xem A4, hạ torch < 2.9 |
| Mất tín hiệu camera | Topic chết | Runner tự cắt ga; kiểm `rostopic hz /csi_cam_0/image_raw` |

## C5. Cây file

```
Jetracer_3D/
├── HUONG_DAN_SMART_CITY.md      ← tài liệu này
├── launch/smart_city.launch      ← roslaunch khi thi
├── scripts/smart_city_node.py    ← ROS node (chế độ frame mới nhất)
├── models/
│   ├── best.onnx                 ← nhận diện 6 lớp ✅
│   └── lane_conditioned.onnx     ← tuỳ chọn, chỉ khi về sau có dữ liệu
├── notebooks/
│   ├── run_smart_city.py         ← CLI + chạy ngoại tuyến
│   ├── smart_city_run.ipynb      ← notebook hiệu chỉnh trên xe
│   ├── logs/                     ← log từng lượt chạy
│   ├── trt_cache/                ← engine TensorRT (build trước giờ thi!)
│   └── smart_city/               ← gói mã nguồn + README.md kỹ thuật
└── tests/test_smart_city.py      ← 93 test, chạy được trên PC
```

## C6. Thứ tự ưu tiên nếu thiếu thời gian

1. **A1** — hiệu chỉnh bám làn trên sa bàn thật. Rẻ (30 phút) và quyết định
   việc xe có bám được đường hay không.
2. **A6** — đo độ trễ. Vượt 300 ms là vi phạm quy định.
3. **A2** — train lại bộ nhận diện trên sa bàn thật. Một biển bỏ sót đắt
   70–140 giây, đây là khoản đầu tư có lời nhất còn lại.
4. **A5** — kiểm chứng biển cấm. 15 phút, tránh rẽ sai cả lượt.
5. **A7** — tinh chỉnh ga.
6. **A3** — hiệu chỉnh vạch dừng. Không ảnh hưởng an toàn (FSM vẫn dừng khi
   thấy đèn đỏ), chỉ ảnh hưởng độ chính xác của điểm tự ước lượng.
7. **A4** — mô hình quỹ đạo. Tuỳ chọn, chỉ làm khi đã dư thời gian và có dữ liệu.
