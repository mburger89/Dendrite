/// Made-up requests of different kinds for measuring how often guesses are right, each asking for a long answer. The last
/// one is answered with thinking on, the others without, so that each kind shows its own text.
struct Prompt {
    let kind: String
    let system: String?
    let user: String
    var thinking = false

    /// Qwen3.8's chat format, as its own template writes it.
    var chat: String {
        let head = system.map { "<|im_start|>system\n\($0)<|im_end|>\n" } ?? ""
        return head + "<|im_start|>user\n\(user)<|im_end|>\n<|im_start|>assistant\n<think>\n" + (thinking ? "" : "\n</think>\n\n")
    }
}

private let shop = """
    struct Item { let name: String; let price: Double; let count: Int; let taxed: Bool }

    func total(of items: [Item], taxRate: Double) -> Double {
        var sum = 0.0
        for i in 0..<items.count {
            let item = items[i]
            if item.taxed == true {
                sum = sum + item.price * Double(item.count) * (1.0 + taxRate)
            } else {
                sum = sum + item.price * Double(item.count)
            }
        }
        return sum
    }

    func names(of items: [Item]) -> String {
        var out = ""
        for i in 0..<items.count {
            out = out + items[i].name
            if i != items.count - 1 { out = out + ", " }
        }
        return out
    }
    """

private let tools = """
    # Tools

    You have access to the following functions:

    <tools>
    {"name": "create_events", "description": "Adds several events to a calendar at once.", "parameters": {"type": "object", "properties": {"events": {"type": "array", "items": {"type": "object", "properties": {"title": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}, "room": {"type": "string"}, "attendees": {"type": "array", "items": {"type": "string"}}, "notes": {"type": "string"}}, "required": ["title", "start", "end"]}}}, "required": ["events"]}}
    </tools>

    If you choose to call a function ONLY reply in the following format with NO suffix:

    <tool_call>
    <function=example_function_name>
    <parameter=example_parameter_1>
    value_1
    </parameter>
    </function>
    </tool_call>
    """

let prompts: [Prompt] = [
    Prompt(kind: "code", system: nil, user: "Write a Swift type for a least-recently-used cache with a capacity, constant-time get and set, and a way to list its keys from newest to oldest. Then write tests for it with Swift Testing."),
    Prompt(kind: "code editing", system: nil, user: "Here is some Swift code:\n\n```swift\n\(shop)\n```\n\nRewrite the whole file so that it reads well, add functions that return the most expensive item, the items of one tax class and a printable receipt, give every declaration a documentation comment, and give the full new file."),
    Prompt(kind: "explanation", system: nil, user: "Explain how a hash table works, what happens when two keys land in the same place, and why it has to grow. Write it for someone who has just started programming, in several paragraphs."),
    Prompt(kind: "story", system: nil, user: "Write a short story of about five paragraphs about a lighthouse keeper who finds a letter in a bottle that is addressed to them."),
    Prompt(kind: "structured data", system: nil, user: "Make up a JSON array of 12 books for a small library. Each has id, title, author, year, genre, pages, available and a list of two or three tags. Reply with the JSON only."),
    Prompt(kind: "tool call", system: tools, user: "Put our planning day into the calendar for Monday 14 June 2027: an opening round 09:00 to 09:45 in room Larch, budget review 10:00 to 11:30 in room Alder, lunch 11:30 to 12:30, roadmap workshop 12:30 to 15:00 in room Larch a closing round 15:15 to 16:00, and on Tuesday 15 June 2027 a follow-up 09:00 to 09:30 in room Alder, a writing hour 09:30 to 10:30 in room Birch and a demo 11:00 to 11:45 in room Larch. Robin, Sasha and Kim attend everything, Noor only the budget review. Add a sentence of notes to each. Put them all into one call, as a JSON array."),
    Prompt(kind: "thinking", system: nil, user: "A train leaves at 08:10 and travels 240 km at 90 km/h, stopping twice for 6 minutes. A second train leaves the same station at 08:40 and travels the same way at 120 km/h without stopping. Where and when does the second pass the first? Work it out carefully.", thinking: true),
    Prompt(kind: "German", system: nil, user: "Erkläre in mehreren Absätzen, wie aus Mehl, Wasser und Salz ein Sauerteigbrot wird, was dabei im Teig geschieht und welche Fehler Anfänger oft machen. Antworte auf Deutsch."),
    Prompt(kind: "Spanish", system: nil, user: "Escribe un relato de unos cinco párrafos sobre una relojera de un pueblo de montaña que recibe un reloj que anda hacia atrás. Responde en español."),
    Prompt(kind: "Japanese", system: nil, user: "はじめて家庭菜園をする人に向けて、ベランダでミニトマトを育てる手順と注意点を、いくつかの段落に分けて詳しく説明してください。日本語で答えてください。"),
]
