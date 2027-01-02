# lumina-en2vi: model nhỏ dịch tiếng Anh sang tiếng Việt

Status: 0.3.0

[English](README.md)

Model dịch được train từ đầu, dành cho phụ đề: game, phim, và lời nói tiếng Anh đã chuyển thành
chữ. Chạy trên CPU, chọn được phong cách xưng hô, theo được bảng thuật ngữ, giữ nguyên các ký hiệu như `{0}` và `<i>`, và
dịch được file SRT.

Đây là model nhỏ nên còn dịch sai. Xem điểm số và hạn chế trong [MODEL_CARD.md](MODEL_CARD.md)
(tiếng Anh) trước khi dùng cho việc quan trọng.

## Cài đặt
Cần có [git](https://git-scm.com/) và [uv](https://docs.astral.sh/uv/). uv tự tải Python 3.12.

```
git clone https://github.com/94-lumina/lumina-en2vi
cd lumina-en2vi
uv sync
```
Sau đó tải [model.zip](https://github.com/94-lumina/lumina-en2vi/releases/latest/download/model.zip)
và giải nén vào thư mục `model` bên trong `lumina-en2vi`, sao cho có file `model/model.bin`.
Không cần GPU.

## Dịch
Trên Windows:
```
.\envi translate "Come with me, I'll show you the way." --style epic
.\envi translate movie.en.srt --style casual
```
Trên hệ khác, thay `.\envi translate` bằng `uv run python -m envi translate`.

Đường dẫn tính từ thư mục repo; file để nơi khác thì ghi đường dẫn đầy đủ. `movie.en.srt` được
dịch thành `movie.vi.srt` nằm cạnh. File đã có chỉ bị ghi đè khi thêm `--force`, còn file gốc
không bao giờ bị ghi đè.

| Tùy chọn | Ý nghĩa |
|---|---|
| `--style TÊN` | phong cách, mặc định `neutral`; áp dụng cho cả file |
| `--glossary FILE` | bảng thuật ngữ, xem bên dưới |
| `--beam N` | lớn hơn 1: chậm hơn, thường hay hơn một chút |
| `--output ĐƯỜNG_DẪN` | nơi ghi file phụ đề |
| `--model THƯ_MỤC` | thư mục model khác |
| `--threads N` | số luồng CPU |

## Bảng thuật ngữ
File văn bản, mỗi dòng một mục `tiếng Anh = tiếng Việt`; dòng bắt đầu bằng `#` được bỏ qua.
```
Warden = Giám Ngục
Iron Gate = Cổng Sắt
```
```
.\envi translate movie.en.srt --style epic --glossary terms.txt
```
Một mục khớp cả từ, không phân biệt hoa thường, kể cả khi có `s`, `es` hoặc `'s` ở cuối. Model
thường làm theo nhưng không phải lúc nào cũng vậy: lệnh sẽ cảnh báo từng thuật ngữ bị thiếu.

## Phong cách
| Phong cách | Tự xưng / gọi người nghe | Dùng cho |
|---|---|---|
| `neutral` | tôi / bạn, hoặc theo ngữ cảnh | lời dẫn, menu, chung |
| `casual` | mình / cậu | bạn bè |
| `formal` | tôi / ông, bà, quý vị | phát biểu trang trọng |
| `rough` | tao / mày | gây gổ hoặc rất thân |
| `epic` | ta / ngươi, ngài | giả tưởng, thần thoại, trung cổ |
| `older_male` | anh / em | người nam lớn tuổi hơn nói với em |
| `younger_to_male` | em / anh | người nhỏ hơn nói với anh |

## Dùng trong phần mềm của bạn
[examples/standalone.py](examples/standalone.py) dùng `model.zip` mà chỉ cần `ctranslate2` và
`sentencepiece`, không cần phần còn lại của repo. Xem mục "Use the model without this code" trong
[README.md](README.md).

Viết bằng ngôn ngữ khác (Rust, C#, C++...) thì chuyển `standalone.py` sang rồi đối chiếu với
[examples/cases.json](examples/cases.json): mỗi ca có câu vào, danh sách mảnh (`pieces`) phải gửi cho
model và câu dịch cuối. `pieces` phải khớp từng mảnh; câu dịch khớp khi dùng đúng phiên bản thư
viện ghi trong file.

Trong `model.zip` có sẵn `standalone.py` và `cases.json` đúng phiên bản của model đó.

## Dành cho phần mềm chạy ONNX
Trang release có thêm `model.onnx.zip`: encoder và decoder ONNX (int8), `spm.model`, `config.json`
và `cases.json`. Cách dùng xem mục "For apps that run ONNX" trong [README.md](README.md).

## Giấy phép
Code và model: Apache-2.0, xem [LICENSE](LICENSE). Nguồn dữ liệu: [NOTICE](NOTICE). Một phần dữ
liệu train do AI sinh.
