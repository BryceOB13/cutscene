// vision_ocr: Apple Vision text recognition and face rectangles over a list of image files.
// Part of cutscene (module R1). Built once into the cache with:
//
//   swiftc -O vision_ocr.swift -o vision_ocr
//   vision_ocr --list frames.txt [--level accurate|fast] [--faces] [--jobs 4] > ocr.jsonl
//
// The first output line is {"revision": 3}, the text request revision in use. Then one JSON object per
// input image, in input order:
//   {"file": "...", "w": 1080, "h": 1920,
//    "text": [{"s": "line text", "c": 0.98, "box": [x, y, w, h],
//              "words": [{"s": "word", "box": [x, y, w, h]}]}],
//    "faces": [{"box": [x, y, w, h], "c": 0.99}]}
// Boxes are in pixels with the origin at the top-left (Vision reports normalized boxes with the
// origin at the bottom-left; this tool converts them). The tool only reads images.
import Foundation
import Vision
import ImageIO
import CoreGraphics

struct Opts {
    var list: String = ""
    var level: VNRequestTextRecognitionLevel = .accurate
    var faces = false
    var jobs = 4
}

func parseArgs() -> Opts {
    var o = Opts()
    var a = Array(CommandLine.arguments.dropFirst())
    while !a.isEmpty {
        let k = a.removeFirst()
        switch k {
        case "--list": o.list = a.isEmpty ? "" : a.removeFirst()
        case "--level": o.level = (!a.isEmpty && a.removeFirst() == "fast") ? .fast : .accurate
        case "--faces": o.faces = true
        case "--jobs": o.jobs = max(1, Int(a.isEmpty ? "4" : a.removeFirst()) ?? 4)
        default:
            FileHandle.standardError.write("unknown argument \(k)\n".data(using: .utf8)!)
            exit(2)
        }
    }
    if o.list.isEmpty {
        FileHandle.standardError.write("usage: vision_ocr --list frames.txt [--level accurate|fast] [--faces] [--jobs N]\n".data(using: .utf8)!)
        exit(2)
    }
    return o
}

func px(_ r: CGRect, _ w: Int, _ h: Int) -> [Double] {
    let x = Double(r.origin.x) * Double(w)
    let y = (1.0 - Double(r.origin.y) - Double(r.size.height)) * Double(h)
    return [x, y, Double(r.size.width) * Double(w), Double(r.size.height) * Double(h)].map { ($0 * 10).rounded() / 10 }
}

func analyse(_ path: String, _ o: Opts) -> [String: Any] {
    var out: [String: Any] = ["file": path]
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        out["error"] = "cannot read image"
        return out
    }
    let w = img.width, h = img.height
    out["w"] = w
    out["h"] = h
    let textReq = VNRecognizeTextRequest()
    textReq.revision = VNRecognizeTextRequestRevision3
    textReq.recognitionLevel = o.level
    textReq.usesLanguageCorrection = true
    textReq.recognitionLanguages = ["en-US"]
    var reqs: [VNRequest] = [textReq]
    let faceReq = VNDetectFaceRectanglesRequest()
    if o.faces { reqs.append(faceReq) }
    let handler = VNImageRequestHandler(cgImage: img, options: [:])
    do { try handler.perform(reqs) } catch {
        out["error"] = "vision failed: \(error)"
        return out
    }
    var lines: [[String: Any]] = []
    for obs in textReq.results ?? [] {
        guard let cand = obs.topCandidates(1).first else { continue }
        var words: [[String: Any]] = []
        let s = cand.string
        s.enumerateSubstrings(in: s.startIndex..<s.endIndex, options: .byWords) { sub, range, _, _ in
            guard let sub = sub else { return }
            if let wb = try? cand.boundingBox(for: range) {
                words.append(["s": sub, "box": px(wb.boundingBox, w, h)])
            }
        }
        lines.append(["s": s, "c": (Double(cand.confidence) * 1000).rounded() / 1000,
                      "box": px(obs.boundingBox, w, h), "words": words])
    }
    out["text"] = lines
    if o.faces {
        var fs: [[String: Any]] = []
        for f in faceReq.results ?? [] {
            fs.append(["box": px(f.boundingBox, w, h), "c": (Double(f.confidence) * 1000).rounded() / 1000])
        }
        out["faces"] = fs
    }
    return out
}

let o = parseArgs()
guard let listText = try? String(contentsOfFile: o.list, encoding: .utf8) else {
    FileHandle.standardError.write("cannot read list \(o.list)\n".data(using: .utf8)!)
    exit(2)
}
let paths = listText.split(separator: "\n").map(String.init).filter { !$0.isEmpty }
var results = [[String: Any]](repeating: [:], count: paths.count)
let lock = NSLock()
let queue = DispatchQueue(label: "ocr", attributes: .concurrent)
let group = DispatchGroup()
let sem = DispatchSemaphore(value: o.jobs)
for (i, p) in paths.enumerated() {
    sem.wait()
    group.enter()
    queue.async {
        let r = autoreleasepool { analyse(p, o) }
        lock.lock(); results[i] = r; lock.unlock()
        sem.signal()
        group.leave()
    }
}
group.wait()
print("{\"revision\": \(VNRecognizeTextRequestRevision3)}")
for r in results {
    if let d = try? JSONSerialization.data(withJSONObject: r, options: [.sortedKeys]),
       let s = String(data: d, encoding: .utf8) {
        print(s)
    }
}
