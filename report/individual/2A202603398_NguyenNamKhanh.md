# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Nam Khánh
- MSSV: 2A202603398
- Link repo và commit code đã chạy: https://github.com/NganConDev/K5-L3A-Track3-Day18-NguyenNamKhanh-2A202603398-MemorySystems4Agent.git (commit code & log: `a2d8556`).
- Python, hệ điều hành, lệnh cài đặt và chạy:
  - Hệ điều hành: macOS (Darwin), Python 3.15.2 trong `.venv`
  - Cài đặt: `python3 -m venv .venv && .venv/bin/python -m pip install -r lab/config/requirements.txt`
  - Kiểm tra & chạy:
    - `.venv/bin/python lab/tools/check_frozen.py`
    - `.venv/bin/python lab/tools/test_lab.py lab/tests/autograder -q`
    - `.venv/bin/python lab/tools/test_lab.py lab/tests/student -q`
    - `.venv/bin/python lab/src/benchmark.py`
    - `.venv/bin/python lab/tools/test_lab.py -q`

## Thiết kế CP1–CP3

- **Token estimator (`estimate_tokens` trong `lab/src/memory_store.py`)**: chuẩn hóa khoảng trắng hai đầu; chuỗi rỗng trả `0`, chuỗi khác rỗng ước lượng theo công thức xác định `max(1, (len(cleaned) + 3) // 4)`. Cả hai agent và `CompactMemoryManager` dùng chung một estimator để phép so sánh công bằng.
- **Persistent `User.md` (`UserProfileStore` trong `lab/src/memory_store.py`)**:
  - `path_for(user_id)` từ chối các ký tự nguy hiểm (`..`, `/`, `\`, `:`, `\x00`) bằng `ValueError`, chuẩn hóa tên thư mục an toàn (kèm hash ngắn nếu có ký tự đặc biệt để hai user khác nhau không trùng file) và kiểm tra `target.is_relative_to(root_resolved)`.
  - Định dạng `User.md` dạng markdown key-value (`- **key**: value`) qua `parse_profile_markdown` và `format_profile_markdown`.
  - Hỗ trợ `read_text`, `write_text`, `edit_text` (thay đúng 1 lần xuất hiện đầu tiên, trả `bool`) và `file_size`.
- **Trích xuất fact, xử lý correction và nhiễu (`extract_profile_updates`)**:
  - Tách câu bằng `vi_text.split_sentences`, bỏ qua câu hỏi (`?`) và câu yêu cầu nhắc lại (`_is_question_or_meta`).
  - Trích xuất các trường trong `PROFILE_FIELDS` (`name`, `location`, `profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food`, `pet`).
  - Với `location`, tách theo mệnh đề tương phản (`nhưng`, `chứ`, `còn`) và loại bỏ mệnh đề phủ định/đi họp (`không còn ở`, `chỉ là nơi`, `đi họp`, `không sống ở`); với chuyển chỗ ở (`từ X sang Y`), chọn địa danh đích.
  - Với `profession`, bỏ qua câu điều kiện (`Nếu...`) và mệnh đề đùa/cũ (`chỉ là câu đùa`, `không còn làm`, `thông tin cũ`), đồng thời nhận diện mẫu `chuyển sang ...`.
  - Khi cập nhật `User.md`, ghi đè khóa tương ứng để bản đính chính mới thay thế fact cũ.
- **Compact memory (`summarize_messages`, `CompactMemoryManager`)**:
  - Lưu trạng thái riêng theo từng `thread_id` (`messages`, `summary`, `compactions`).
  - Khi tổng token của `summary` + `messages` vượt `threshold_tokens` và `len(messages) > keep_messages`, giữ nguyên `keep_messages` tin nhắn gần nhất, nén phần cũ hơn vào `summary` bằng `_merge_summaries`, và chỉ tăng `compactions` khi có tin nhắn cũ được nén.
  - Ưu tiên giữ các dòng `[fact]` đã trích xuất khi gộp summary để các fact quan trọng ở đầu hội thoại (như tên user) không bị mất qua nhiều lần compact.
- **Tách Baseline và Advanced (`lab/src/agent_baseline.py`, `lab/src/agent_advanced.py`)**:
  - `BaselineAgent` chỉ lưu `SessionState` theo `thread_id` trong RAM, không đọc/ghi `User.md`, không chia sẻ fact qua `user_id`.
  - `AdvancedAgent` thực hiện theo thứ tự: `extract_profile_updates` → cập nhật `User.md` (chỉ ghi khi có update mới) → `compact_memory.append` với thread scoped `f"{user_id}::{thread_id}"` → `_estimate_prompt_context_tokens` (`User.md` + `summary` + recent messages, tính message hiện tại đúng một lần) → `_offline_response` → append assistant và cộng counter.

## Hai bảng benchmark CP4

Nguồn log chạy thật: `lab/results/benchmark.txt`.

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|-------------------|-------------------------|----------------------|------------------|-----------------------|-------------|
| Baseline | 2879              | 12947                   | 0.00                 | 1.00             | 0                     | 0           |
| Advanced | 3081              | 22037                   | 0.64                 | 3.57             | 419                   | 0           |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|-------------------|-------------------------|----------------------|------------------|-----------------------|-------------|
| Baseline | 2809              | 22702                   | 0.00                 | 1.00             | 0                     | 0           |
| Advanced | 2975              | 9324                    | 0.67                 | 3.67             | 398                   | 17          |

- **Công thức quality (0–5)**: `heuristic_quality(answer, expected) = round(min(5.0, max(0.0, 4.0 * recall_points(answer, expected) + length_bonus)), 2)`, với `length_bonus = 1.0` nếu độ dài chuỗi đã strip nằm trong `10..500` ký tự, `0.5` nếu khác rỗng ngoài khoảng đó, và `0.0` nếu rỗng. Đây là heuristic offline dựa trên độ khớp chuỗi kỳ vọng và độ dài tối thiểu, không phải đánh giá ngữ nghĩa của LLM thật.
- **Chuẩn hóa recall**: chuẩn hóa Unicode NFC và `casefold()` cho cả `answer` và từng chuỗi trong `expected_contains`; khớp đủ tất cả = `1.0`, khớp một phần = `0.5`, không khớp hoặc `expected` rỗng = `0.0`.
- **Phạm vi cộng chỉ số & state sạch**: mỗi suite chạy trong `tempfile.TemporaryDirectory()` riêng với `dataclasses.replace(config, state_dir=...)`; mỗi câu hỏi recall chạy trên một thread mới (`f"{conv_id}::recall::{idx}"`) ngay sau conversation tương ứng; mọi counter (`Agent tokens only`, `Prompt tokens processed`, `Compactions`) cộng cả training thread và recall thread; `Memory growth (bytes)` tính bằng tổng kích thước `User.md` của các user trong suite sau trừ trước. Hai lần chạy liên tiếp `benchmark.py` cho kết quả giống hệt nhau.

## Phân tích và test CP5

- **Recall qua instance mới**: `BaselineAgent` chỉ giữ lịch sử theo `thread_id` trên RAM nên đạt recall `0.00` ở mọi thread recall mới. `AdvancedAgent` đọc lại `User.md` từ đĩa nên giữ được fact ngay cả khi khởi tạo instance mới hoặc mở thread mới.
- **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard)**: mỗi conversation trong Standard chỉ dài ~10 lượt ngắn, chưa vượt ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`), nên `AdvancedAgent` không giảm được lịch sử mà còn mang thêm nội dung `User.md` vào mỗi lượt (`22037` vs `12947` prompt tokens).
- **Compact thay đổi prompt load thế nào ở thread dài (Stress)**: khi hội thoại dài vượt ngưỡng (`17` compactions), `CompactMemoryManager` chỉ giữ `keep_messages = 4` tin nhắn gần nhất và nén phần cũ thành `summary` ngắn gọn, giúp `Prompt tokens processed` giảm từ `22702` (Baseline) xuống `9324` (Advanced, giảm ~58.9%).
- **Memory growth, fact sai, summary và giới hạn so khớp chuỗi**: `User.md` tăng `419` bytes (Standard) và `398` bytes (Stress). Các ca recall bị thiếu điểm (`0.64` / `0.67`) chủ yếu do một số câu hỏi tổng hợp hoặc mẫu diễn đạt phức tạp trong dataset (ví dụ trích xuất `response_style` hoặc `interests` nhiều ý) chưa phủ hết bằng rule regex đơn giản. Ngoài ra, phép chấm so khớp chuỗi không kiểm tra được ngữ nghĩa nếu câu trả lời chứa đồng thời giá trị cũ và mới; vì vậy test correction kiểm tra tường minh giá trị cũ không được xuất hiện.
- **Bốn test cá nhân + test bổ sung ngoài dataset (`lab/tests/student/test_agents.py`)**:
  - `test_user_markdown_read_write_edit`: kiểm tra CRUD `User.md`, `edit_text` thay đúng 1 lần, và `ValueError` khi path traversal (`../escape`).
  - `test_compact_trigger`: kiểm tra nén lịch sử khi vượt ngưỡng, giữ đúng `keep_messages`, bảo toàn fact sớm (`Bảo Minh`) trong summary và cô lập thread `t2`.
  - `test_cross_session_recall`: kiểm tra `BaselineAgent` quên ở `session_2` trong khi `AdvancedAgent` sau khi tạo lại instance vẫn nhớ tên và nơi ở.
  - `test_compact_reduces_prompt_load_on_long_thread`: kiểm tra `AdvancedAgent` có `compactions > 0` và `prompt_token_usage` nhỏ hơn `BaselineAgent` trên luồng 20 lượt dài.
  - `test_correction_and_noise_outside_dataset` (ngoài dataset): kiểm tra đính chính nơi ở (`Cần Thơ` → `Quy Nhơn`) và bỏ qua nhiễu đi họp (`Vinh`) / câu đùa (`Team lead`).
  - Bằng chứng chạy thật: `lab/results/pytest-core.txt` (`27 passed`), `lab/results/pytest-student.txt` (`5 passed`), và `lab/tools/test_lab.py -q` (`52 passed`).
- **Một lỗi đã phát hiện và sửa**: trong quá trình kiểm tra câu đính chính nghề nghiệp (`"Mình không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer."`), hàm `_extract_profession` ban đầu chưa loại trừ cụm phủ định `"không còn làm"` và chưa bắt mẫu `"chuyển sang ..."`. Sau khi bổ sung `_JOKE_CLAUSE_RE` với `"không còn làm"` / `"thông tin cũ"` và mẫu `"chuyển sang"` trong `lab/src/memory_store.py`, các test `cp3` (`test_correction_questions_and_noise`) và `test_correction_and_noise_outside_dataset` đều pass.

## Bonus và tự đánh giá

- Không thực hiện phần bonus (chỉ hoàn thiện phần offline bắt buộc 100 điểm).
- Tự đánh giá theo rubric bắt buộc:
  - CP1 (30đ): hoàn thiện `estimate_tokens`, `UserProfileStore`, `extract_profile_updates`, `summarize_messages`, `CompactMemoryManager` — pass toàn bộ test `cp1`.
  - CP2 (10đ): hoàn thiện `BaselineAgent` — pass toàn bộ test `cp2`.
  - CP3 (25đ): hoàn thiện `AdvancedAgent` — pass toàn bộ test `cp3`.
  - CP4 (20đ): hoàn thiện `benchmark.py` với hai bảng Standard/Stress và 6 chỉ số — pass toàn bộ test `cp4`.
  - CP5 (15đ): hoàn thiện 4+1 test cá nhân, lưu đủ 3 file log thật và báo cáo cá nhân — pass `52/52` test và `check_frozen.py` (`39/39`).

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phần hỗ trợ**: sử dụng trợ lý AI trong IDE để hỗ trợ rà soát yêu cầu checkpoint, viết mã triển khai `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, `test_agents.py`, và tổng hợp báo cáo; mọi kết quả test và benchmark đều được chạy kiểm chứng trực tiếp qua `.venv/bin/python`.
- **Tài liệu tham khảo**: `README.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/SUBMISSION.md`, `docs/student_guide.md`, `lab/src/vi_text.py`.
- **Khó khăn và quyết định thiết kế**: việc trích xuất fact tiếng Việt bằng rule cho tiếng Việt tự nhiên dễ nhầm giữa thông tin cũ/câu đùa/nơi đi họp với fact hiện tại; quyết định tách câu theo mệnh đề tương phản trước khi trích xuất giúp giảm sai lệch khi đính chính, đồng thời giữ kiến trúc đơn giản, xác định và dễ kiểm chứng.
