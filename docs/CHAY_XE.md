# Chạy xe Smart City — thẻ chạy

Mục tiêu của tờ này: **bánh xe quay**. Không đo đạc, không đọc log, không chấm
điểm. Phần phân tích sau lượt chạy nằm ở `HUONG_DAN_SMART_CITY.md`.

---

## 0. Ba mươi giây trước khi bấm Enter

- **Kê bánh sau lên khỏi mặt đất** cho lần chạy đầu trong ngày. Nếu có gì sai
  thì xe quay bánh tại chỗ, không phi vào tường.
- Công tắc nguồn motor **trong tầm tay trái**. Đó là cái phanh thật sự.
- Pin đã sạc. Ga phụ thuộc điện áp — pin yếu thì cùng một lệnh `throttle` sẽ cho
  xe chạy chậm hơn hẳn.

---

## 1. Một lệnh là xe chạy

```bash
cd ~/catkin_ws && source devel/setup.bash
roslaunch jetracer smart_city.launch signs:=5 auto_start:=true throttle:=0.12
```

`auto_start:=true` là thứ làm xe lăn bánh ngay khi có frame đầu tiên.

**Bỏ tham số đó đi thì xe đứng im vĩnh viễn** — không phải lỗi, node đang chờ
hiệu lệnh xuất phát từ một terminal khác. Đây là lý do số một khiến người ta
tưởng xe hỏng. Ngày thi thì mới cần chế độ chờ; lúc test thì không.

`throttle:=0.12` chậm hơn mặc định `0.18`. Chạy được rồi hãy nâng lên.

---

## 2. Dừng xe

| Cách | Khi nào |
|---|---|
| `Ctrl+C` ở terminal đang chạy roslaunch | bình thường — node cắt ga và trả lái về 0 |
| Gạt công tắc nguồn motor | xe đang lao vào chỗ không nên lao |

Xe cũng **tự dừng sau 300 giây**. Đó là giới hạn một lượt thi, không phải lỗi.

---

## 3. Ba dòng cần liếc, không cần đọc log

Ngay sau khi gõ lệnh, chỉ cần thấy đủ ba dòng này là xe đang chạy:

```
[smart_city] nạp bộ nhận diện: .../models/best.onnx
[waypoints] bám làn bằng xử lý ảnh cổ điển (không cần dữ liệu).
[runner] XUẤT PHÁT - giới hạn 300 s
```

Dòng `XUẤT PHÁT` là dấu hiệu duy nhất cần tìm.

### Và một dòng tuyệt đối không được có

```
[smart_city] không nạp được NvidiaRacecar (...), chuyển sang dry-run.
```

Đây là cái bẫy khó chịu nhất của cả hệ thống: node **vẫn chạy hoàn toàn bình
thường**, vẫn nhận diện biển, vẫn in `XUẤT PHÁT`, vẫn publish trạng thái — chỉ
có điều motor không hề được cấp lệnh. Mọi thứ trông đúng và xe thì không nhúc
nhích. Thấy dòng này thì dừng lại xử lý driver, đừng chỉnh gì khác.

---

## 4. Xe không chạy — sáu nguyên nhân theo thứ tự hay gặp

| Hiện tượng trên terminal | Nguyên nhân | Xử lý |
|---|---|---|
| in `đang chờ: rostopic pub ...` rồi im | quên `auto_start:=true` | thêm vào, hoặc mở terminal khác: `rostopic pub -1 /smart_city/start std_msgs/Bool "data: true"` |
| đứng im vài phút, không in thêm gì | TensorRT đang build engine lần đầu | **chờ**. Xem mục 6 |
| có dòng `chuyển sang dry-run` | driver motor chưa lên | kiểm nguồn motor, `sudo i2cdetect -y -r 1` |
| in `XUẤT PHÁT` mà bánh vẫn im | còn sót `dry_run:=true` từ lần chạy trước | bỏ tham số đó |
| chạy đúng 300 s rồi tự tắt | hết `time_limit` | `time_limit:=600` |
| không in gì sau dòng `subscribe` | camera chưa lên | `rostopic hz /csi_cam_0/image_raw` |

---

## 5. Tham số chỉnh ngay trên dòng lệnh

```bash
throttle:=0.12        # ga cơ sở (mặc định 0.18) - hạ xuống khi chưa tin xe
lookahead:=0.45       # L_d của Pure Pursuit; nhỏ hơn = bám sát hơn, dễ lắc hơn
time_limit:=600       # bỏ giới hạn 5 phút khi đang test
dry_run:=true         # chạy đủ mọi thứ nhưng KHÔNG cấp lệnh motor
camera:=false         # khi đã tự chạy csi_camera.launch ở terminal khác
signs:=5              # tổng số biển trên sa bàn
```

---

## 6. Lần đầu chạy sau khi đổi file `.onnx`

TensorRT phải build engine, mất vài phút và trong lúc đó terminal **trông như bị
treo**. Làm trước, đừng để nó xảy ra khi đang cần xe chạy:

```bash
roslaunch jetracer smart_city.launch dry_run:=true auto_start:=true
# chờ tới khi in XUẤT PHÁT, rồi Ctrl+C
ls ~/catkin_ws/src/jetracer/notebooks/trt_cache/      # phải có file .engine
```

Cache mất hiệu lực mỗi lần bạn thay `.onnx`. Đổi mô hình là build lại.

---

## 7. Chạy không qua ROS

```bash
roslaunch jetracer csi_camera.launch                 # terminal 1
cd ~/catkin_ws/src/jetracer/notebooks                # terminal 2
python3 run_smart_city.py --signs 5 --auto-start --throttle 0.12
```

Bỏ `--auto-start` thì script chờ bạn gõ Enter. Thêm `--dry-run` để motor không
có điện.

---

## 8. Thử mô hình quỹ đạo đã train

```bash
roslaunch jetracer smart_city.launch auto_start:=true throttle:=0.10 \
          lane_model:=../models/lane_conditioned_wip.onnx
```

Truyền đường dẫn tường minh như trên thì **không** ảnh hưởng gì tới lần chạy
bình thường — bỏ tham số ra là quay lại bám làn cổ điển ngay.

Đổi tên file thành `lane_conditioned.onnx` là xe tự dùng mô hình đó **mọi lượt
chạy về sau**. Chỉ làm khi mô hình đã chạy tốt hơn `lane_centre.py` trên sa bàn
thật.

---

## 9. Ngày thi thì khác

Bỏ `auto_start:=true` đi, vì xuất phát sớm bị trừ điểm:

```bash
# Terminal 1 - dựng sẵn, xe chưa chạy
roslaunch jetracer smart_city.launch signs:=5 throttle:=0.18

# Terminal 2 - đúng lúc BTC ra hiệu lệnh
rostopic pub -1 /smart_city/start std_msgs/Bool "data: true"
```
