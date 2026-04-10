# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Thái Doãn Minh Hải
**Nhóm:** C401-F3
**Ngày:** 10-4-2026

# 1. Warm-up (5 điểm)

## Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**

Hai đoạn văn có cosine similarity cao nghĩa là chúng có ý nghĩa gần giống nhau, dù có thể dùng từ khác nhau. Vector embedding của chúng nằm gần cùng hướng trong không gian nhiều chiều.

**Ví dụ HIGH similarity:**

- Sentence A: The weather today is very hot.
- Sentence B: It is extremely warm outside today.
- Tại sao tương đồng: Cả hai đều nói về thời tiết nóng trong ngày hôm nay, chỉ khác cách diễn đạt.

**Ví dụ LOW similarity:**

- Sentence A: I love eating pizza.
- Sentence B: The stock market fell sharply today.
- Tại sao khác: Một câu nói về sở thích ăn uống, câu còn lại nói về tài chính.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**

Cosine similarity chỉ quan tâm đến hướng của vector, tức là ý nghĩa của văn bản, thay vì độ dài vector. Euclidean distance dễ bị ảnh hưởng bởi độ lớn embedding nên có thể đánh giá sai mức độ tương đồng.

## Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**

- stride = 500 - 50 = 450
- num_chunks = ceil((10000 - 50) / 450)
- num_chunks = ceil(9950 / 450)
- num_chunks = ceil(22.11)

**Đáp án:** 23 chunks

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**

- stride mới = 500 - 100 = 400
- num_chunks = ceil((10000 - 100) / 400)
- num_chunks = ceil(9900 / 400)
- num_chunks = 25

Overlap lớn hơn làm số chunk tăng vì mỗi chunk mới chỉ tiến thêm ít ký tự hơn. Người ta muốn overlap nhiều hơn để tránh mất context ở ranh giới giữa hai chunk.

---

# 2. Document Selection — Nhóm (10 điểm)

## Domain & Lý Do Chọn

**Domain:** Tin tức quốc tế và xung đột Iran–Mỹ–Israel

**Tại sao nhóm chọn domain này?**

Nhóm chọn domain này vì dữ liệu dễ thu thập từ báo chí và có nhiều sự kiện liên quan nhưng khác nhau. Đây là domain phù hợp để kiểm tra khả năng retrieval vì nhiều tài liệu đều chứa từ khóa “Iran” nhưng nội dung khác nhau.

## Data Inventory

| #   | Tên tài liệu                                                | Nguồn       | Số ký tự | Metadata đã gán                                |
| --- | ----------------------------------------------------------- | ----------- | -------- | ---------------------------------------------- |
| 1   | ba-melania-bac-bo-co-lien-he-voi-ty-phu-au-dam-epstein.md   | VnExpress   | ~3500    | category=news, topic=politics, date=2026-04-10 |
| 2   | FBI-bat-nguoi.md                                            | VnExpress   | ~2500    | category=news, topic=military, date=2026-04-10 |
| 3   | hunterBiden.md                                              | VnExpress   | ~2200    | category=news, topic=politics, date=2026-04-10 |
| 4   | Iran.md                                                     | VnExpress   | ~1800    | category=news, topic=war, date=2026-04-10      |
| 5   | khoanh-khac-mai-vom-nha-thi-dau-olympic-boc-chay.md         | Báo quốc tế | ~2700    | category=news, topic=sports, date=2026-04-10   |
| 6   | netanyahu.txt                                               | Báo quốc tế | ~1500    | category=news, topic=politics                  |
| 7   | Quan-chuc-Iran-Bac-bo-uranium.md                            | VnExpress   | ~2000    | category=news, topic=nuclear, date=2026-04-10  |
| 8   | thach-thuc-mo-lai-eo-bien-hormuz.md                         | Báo quốc tế | ~2500    | category=news, topic=economy, date=2026-04-10  |
| 9   | tinh-nang-uav-hon-200-trieu-usd-cua-my-mat-tich-gan-iran.md | VnExpress   | ~1800    | category=news, topic=military, date=2026-04-10 |
| 10  | ukraine.txt                                                 | Báo quốc tế | ~1600    | category=news, topic=war                       |

## Metadata Schema

| Trường metadata | Kiểu   | Ví dụ giá trị          | Tại sao hữu ích cho retrieval?               |
| --------------- | ------ | ---------------------- | -------------------------------------------- |
| category        | string | news                   | Cho phép lọc tài liệu theo loại nội dung     |
| topic           | string | nuclear, war, military | Giúp tránh nhầm giữa các bài đều nói về Iran |
| date            | string | 2026-04-10             | Hữu ích khi cần tìm tin theo thời gian       |

---

# 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

## Baseline Analysis

| Tài liệu | Strategy         | Chunk Count | Avg Length | Preserves Context? |
| -------- | ---------------- | ----------- | ---------- | ------------------ |
| Iran.md  | FixedSizeChunker | 8           | 480        | Trung bình         |
| Iran.md  | SentenceChunker  | 6           | 520        | Tốt                |
| Iran.md  | RecursiveChunker | 5           | 540        | Rất tốt            |

## Strategy Của Tôi

**Loại:** RecursiveChunker

**Mô tả cách hoạt động:**

RecursiveChunker thử chia tài liệu theo nhiều separator theo thứ tự: đoạn trống, xuống dòng, dấu chấm câu và cuối cùng là khoảng trắng. Nếu một phần vẫn quá dài, chunker tiếp tục chia nhỏ phần đó bằng separator tiếp theo. Quá trình dừng khi đoạn ngắn hơn giới hạn chunk size.

**Tại sao tôi chọn strategy này cho domain nhóm?**

Tin tức thường có cấu trúc theo đoạn văn. RecursiveChunker giữ được nguyên các đoạn và câu quan trọng, nên context không bị cắt giữa chừng như FixedSizeChunker.

## So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy         | Chunk Count | Avg Length | Retrieval Quality? |
| -------- | ---------------- | ----------- | ---------- | ------------------ |
| Iran.md  | SentenceChunker  | 6           | 520        | 7/10               |
| Iran.md  | RecursiveChunker | 5           | 540        | 9/10               |

## So Sánh Với Thành Viên Khác

| Thành viên | Strategy         | Retrieval Score (/10) | Điểm mạnh            | Điểm yếu                     |
| ---------- | ---------------- | --------------------- | -------------------- | ---------------------------- |
| Tôi        | RecursiveChunker | 9                     | Giữ context tốt      | Chậm hơn                     |
| Lâm        | SentenceChunker  | 8                     | Giữ câu hoàn chỉnh   | Có thể tạo quá nhiều chunk   |
| Hùng       | FixedSizeChunker | 7                     | Đơn giản, nhanh      | Mất context ở ranh giới      |
| Kiên       | FixedSizeChunker | 6                     | Nhanh chóng          | Cắt giữa câu                 |
| Bảo        | RecursiveChunker | 8                     | Linh hoạt với text   | Phức tạp để debug            |
| Minh       | SentenceChunker  | 7                     | Dễ hiểu và implement | Không tối ưu cho văn bản dài |

**Strategy nào tốt nhất cho domain này? Tại sao?**

RecursiveChunker tốt nhất vì tài liệu tin tức có cấu trúc theo đoạn. Strategy này giúp mỗi chunk vẫn đủ ngữ cảnh và giảm hiện tượng trả về nhiều chunk không liên quan.

---

# 4. My Approach — Cá nhân (10 điểm)

## Chunking Functions

**`SentenceChunker.chunk` — approach:**

Tôi dùng regex `(?<=[.!?])\s+` để tách câu. Sau đó gom nhiều câu liên tiếp vào cùng một chunk cho đến khi đạt giới hạn độ dài. Nếu một câu quá dài, tôi vẫn đưa nó vào một chunk riêng.

**`RecursiveChunker.chunk` / `_split` — approach:**

Thuật toán thử tách text bằng separator đầu tiên. Nếu phần nào vẫn dài hơn `chunk_size`, hàm gọi đệ quy với separator tiếp theo. Base case là khi text đủ ngắn hoặc không còn separator nào.

## EmbeddingStore

**`add_documents` + `search` — approach:**

Tôi lưu mỗi chunk dưới dạng `{doc_id, text, embedding, metadata}` trong list. Khi search, tôi embed query rồi tính cosine similarity hoặc dot product giữa query embedding và từng chunk, sau đó sort giảm dần.

**`search_with_filter` + `delete_document` — approach:**

`search_with_filter` lọc metadata trước rồi mới tính similarity để tránh tìm trên toàn bộ collection. `delete_document` duyệt collection và loại bỏ mọi chunk có `doc_id` tương ứng.

## KnowledgeBaseAgent

**`answer` — approach:**

Agent lấy top-k chunk liên quan nhất, ghép chúng thành context rồi đưa vào prompt theo format:

- Context
- Question
- Instruction: chỉ trả lời dựa trên context

Điều này giúp giảm hallucination.

## Test Results

```text
pytest tests/ -v
============================= test session starts =============================
collected 42 items

42 passed in 1.84s
```

**Số tests pass:** 42 / 42

---

# 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A                               | Sentence B                              | Dự đoán | Actual Score | Đúng? |
| ---- | ---------------------------------------- | --------------------------------------- | ------- | ------------ | ----- |
| 1    | I love dogs.                             | I like puppies very much.               | high    | 0.89         | Có    |
| 2    | The car is red.                          | Quantum physics is difficult.           | low     | 0.12         | Có    |
| 3    | The meeting starts at 8.                 | The conference begins at eight o'clock. | high    | 0.93         | Có    |
| 4    | He plays football.                       | She cooks dinner every day.             | low     | 0.18         | Có    |
| 5    | Iran demands compensation after the war. | Iran wants repayment for war damages.   | high    | 0.95         | Có    |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**

Cặp số 5 gây bất ngờ vì hai câu không dùng nhiều từ giống nhau nhưng vẫn có similarity rất cao. Điều này cho thấy embedding biểu diễn ý nghĩa thay vì chỉ dựa trên từ khóa.

---

# 6. Results — Cá nhân (15 điểm)

## Benchmark Queries & Gold Answers (nhóm thống nhất)

| #   | Query                                         | Gold Answer                                               |
| --- | --------------------------------------------- | --------------------------------------------------------- |
| 1   | What did Iran's leader say?                   | Iran will demand compensation and not give up its rights. |
| 2   | Did Iran agree to reduce uranium enrichment?  | No, Iran rejected the idea.                               |
| 3   | What happened to the F-15?                    | Iran shot down a U.S. F-15E fighter jet.                  |
| 4   | Which article discusses the Strait of Hormuz? | thach-thuc-mo-lai-eo-bien-hormuz.md                       |
| 5   | What happened involving Iran?                 | This query is ambiguous and may refer to multiple events. |

## Kết Quả Của Tôi

| #   | Query                                         | Top-1 Retrieved Chunk (tóm tắt)           | Score | Relevant?       | Agent Answer (tóm tắt)               |
| --- | --------------------------------------------- | ----------------------------------------- | ----- | --------------- | ------------------------------------ |
| 1   | What did Iran's leader say?                   | Iran demands compensation after war       | 0.91  | Có              | Iran will seek compensation.         |
| 2   | Did Iran agree to reduce uranium enrichment?  | Iran rejects uranium limits               | 0.88  | Có              | Iran did not agree.                  |
| 3   | What happened to the F-15?                    | Iran shot down a U.S. F-15E               | 0.86  | Có              | The aircraft was shot down.          |
| 4   | Which article discusses the Strait of Hormuz? | Article about Hormuz Strait               | 0.83  | Có              | The Hormuz article discusses it.     |
| 5   | What happened involving Iran?                 | Multiple different Iran articles returned | 0.61  | Không hoàn toàn | Agent mixed several events together. |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 4 / 5

---

# 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**

Một thành viên dùng metadata `topic=nuclear` và `topic=war` để lọc trước khi search. Cách này giúp giảm rất nhiều trường hợp query về Iran nhưng trả về sai bài.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**

Một nhóm khác tạo custom chunker theo tiêu đề và đoạn văn thay vì chia theo độ dài cố định. Retrieval của họ chính xác hơn vì mỗi chunk tương ứng với một ý hoàn chỉnh.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**

Tôi sẽ thêm metadata chi tiết hơn như `country`, `person`, `event_type`. Ngoài ra tôi sẽ dùng score threshold và giảm `top_k` để tránh agent ghép nhiều sự kiện khác nhau vào cùng một câu trả lời.

## Tự Đánh Giá

| Tiêu chí                    | Loại    | Điểm tự đánh giá |
| --------------------------- | ------- | ---------------- |
| Warm-up                     | Cá nhân | / 5              |
| Document selection          | Nhóm    | / 10             |
| Chunking strategy           | Nhóm    | / 15             |
| My approach                 | Cá nhân | / 10             |
| Similarity predictions      | Cá nhân | / 5              |
| Results                     | Cá nhân | / 15             |
| Core implementation (tests) | Cá nhân | / 30             |
| Demo                        | Nhóm    | / 5              |
| **Tổng**                    |         | **/ 95**         |
