// A page in the WebKit of this macOS, which is that of Safari, in a window that nobody sees.
//
//   safari <address> <width> <height>
//
// Says {"id": 0} when the page is there, or with an "error" why it is not. Then it reads a question
// from every line, such as {"id": 1, "script": "return 'yes'"}, and answers with a line:
// {"id": 1, "text": "yes"} or {"id": 1, "error": "…"}. What the page complains about comes as
// {"complaint": "…"}. It ends with its input, and keeps nothing.
import AppKit
import WebKit

func say(_ words: [String: Any]) {
  guard let line = try? JSONSerialization.data(withJSONObject: words) else { return }
  FileHandle.standardOutput.write(line + Data("\n".utf8))
}

final class Page: NSObject, WKNavigationDelegate, WKScriptMessageHandler {
  /// Before anything else on the page.
  static let hook = """
    const complain = (...words) => webkit.messageHandlers.complaints.postMessage(words.join(" "));
    console.error = complain;
    addEventListener("error", ({ message }) => complain(message));
    addEventListener("unhandledrejection", ({ reason }) => complain(reason));
    """
  let view: WKWebView
  let window: NSWindow

  init(address: URL, size: NSSize) {
    let configuration = WKWebViewConfiguration()
    configuration.websiteDataStore = .nonPersistent()
    view = WKWebView(frame: NSRect(origin: .zero, size: size), configuration: configuration)
    let place = NSRect(origin: NSPoint(x: -9999, y: -9999), size: size)
    window = NSWindow(contentRect: place, styleMask: .borderless, backing: .buffered, defer: false)
    super.init()
    let content = configuration.userContentController
    content.add(self, name: "complaints")
    content.addUserScript(
      WKUserScript(source: Page.hook, injectionTime: .atDocumentStart, forMainFrameOnly: true))
    // A page that nobody sees gets no frames, unless WebKit does not look whether it is seen.
    view.perform(Selector(("_setWindowOcclusionDetectionEnabled:")), with: nil)
    view.navigationDelegate = self
    window.contentView = view
    window.orderBack(nil)
    view.load(URLRequest(url: address))
  }

  func answer(_ line: String) {
    guard let question = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
      let id = question["id"], let script = question["script"] as? String
    else { return say(["complaint": "not a question: \(line)"]) }
    view.callAsyncJavaScript(script, arguments: [:], in: nil, in: .page) { result in
      switch result {
      case .success(let value):
        say(["id": id, "text": value as? String ?? ""])
      case .failure(let error):
        let why = (error as NSError).userInfo["WKJavaScriptExceptionMessage"]
        say(["id": id, "error": why as? String ?? error.localizedDescription])
      }
    }
  }

  func webView(_: WKWebView, didFinish _: WKNavigation!) { say(["id": 0]) }

  func webView(
    _: WKWebView, didFailProvisionalNavigation _: WKNavigation!, withError error: Error
  ) { say(["id": 0, "error": error.localizedDescription]) }

  func webViewWebContentProcessDidTerminate(_: WKWebView) {
    say(["complaint": "the page has crashed"])
  }

  func userContentController(_: WKUserContentController, didReceive message: WKScriptMessage) {
    say(["complaint": "\(message.body)"])
  }
}

let words = CommandLine.arguments
guard words.count == 4, let address = URL(string: words[1]),
  let width = Double(words[2]), let height = Double(words[3])
else { fatalError("usage: safari <address> <width> <height>") }

// Without a place in the Dock, and without taking the keyboard from anybody.
NSApplication.shared.setActivationPolicy(.accessory)
let page = Page(address: address, size: NSSize(width: width, height: height))
Thread.detachNewThread {
  while let line = readLine() { DispatchQueue.main.async { page.answer(line) } }
  exit(0)
}
NSApplication.shared.run()
