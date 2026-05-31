import datetime
import logging as rel_log
import os
import shutil
from datetime import timedelta

import cv2
from paddlex import deploy
from flask import *

import core.main

UPLOAD_FOLDER = r'./uploads'

ALLOWED_EXTENSIONS = set(['png', 'jpg', 'jpeg', 'bmp'])
app = Flask(__name__)
app.secret_key = 'secret!'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

werkzeug_logger = rel_log.getLogger('werkzeug')
werkzeug_logger.setLevel(rel_log.ERROR)

# 解决缓存刷新问题
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = timedelta(seconds=1)


# 添加header解决跨域
@app.after_request
def after_request(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Credentials'] = 'true'
    response.headers['Access-Control-Allow-Methods'] = 'POST'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, X-Requested-With'
    return response


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1] in ALLOWED_EXTENSIONS


@app.route('/')
def hello_world():
    return redirect(url_for('static', filename='./index.html'))


@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    file = request.files['file']
    print(datetime.datetime.now(), file.filename)
    if file and allowed_file(file.filename):
        # 统一把任意上传格式转换为 png 走后续流程
        # 否则 process.py / get_feature.py 内部硬编码读 .png 会失败
        base_name = os.path.splitext(file.filename)[0]
        png_filename = base_name + '.png'

        tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(tmp_path)

        src_path = os.path.join(app.config['UPLOAD_FOLDER'], png_filename)
        image_path = os.path.join('./tmp/ct', png_filename)
        img = cv2.imread(tmp_path)
        if img is None:
            print(f'[upload] 无法读取上传文件: {tmp_path}')
            return jsonify({'status': 0, 'msg': 'unreadable image'})
        cv2.imwrite(src_path, img)
        cv2.imwrite(image_path, img)

        print(src_path, image_path)
        pid, image_info = core.main.c_main(image_path, current_app.model)
        return jsonify({'status': 1,
                        'image_url': 'http://127.0.0.1:5003/tmp/ct/' + pid,
                        'draw_url': 'http://127.0.0.1:5003/tmp/draw/' + pid,
                        'image_info': image_info
                        })

    print(f'[upload] 不支持的扩展名: {file.filename}')
    return jsonify({'status': 0, 'msg': 'invalid extension'})


@app.route("/download", methods=['GET'])
def download_file():
    # 需要知道2个参数, 第1个参数是本地目录的path, 第2个参数是文件名(带扩展名)
    return send_from_directory('data', 'testfile.zip', as_attachment=True)


# show photo
@app.route('/tmp/<path:file>', methods=['GET'])
def show_photo(file):
    if request.method == 'GET':
        if not file is None:
            image_data = open(f'tmp/{file}', "rb").read()
            response = make_response(image_data)
            response.headers['Content-Type'] = 'image/png'
            return response

if __name__ == '__main__':
    files = [
        'uploads', 'tmp/ct', 'tmp/draw',
        'tmp/image', 'tmp/mask', 'tmp/uploads'
    ]
    for ff in files:
        if not os.path.exists(ff):
            os.makedirs(ff)
    with app.app_context():
        current_app.model = deploy.Predictor(
            './core/net/inference_model', use_gpu=False)
    app.run(host='0.0.0.0', port=5003, threaded=True, debug=True)
