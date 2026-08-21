python3 -m smart_city.label_lane prepare
python3 -m smart_city.label_lane label ../data/lane_waypoints --prelabel
python3 -m smart_city.label_lane stats ../data/lane_waypoints --montage /tmp/labels.png
python3 -m smart_city.lane_model ../data/lane_waypoints --epochs 60 --freeze --onnx ../models/lane_conditioned.onnx