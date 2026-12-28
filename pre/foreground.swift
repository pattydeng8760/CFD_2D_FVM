// Extract the foreground instances detected by Apple Vision on macOS 14+.
// Input: oriented RGB file. Output: single-channel foreground mask, white inside.
import Foundation
import Vision
import CoreImage

if #available(macOS 14.0, *) {
    let source = URL(fileURLWithPath: CommandLine.arguments[1])
    let destination = URL(fileURLWithPath: CommandLine.arguments[2])
    let handler = VNImageRequestHandler(url: source, options: [:])
    let request = VNGenerateForegroundInstanceMaskRequest()
    try handler.perform([request])
    guard let objects = request.results?.first, !objects.allInstances.isEmpty else {
        print("No foreground found. Try a transparent PNG.")
        exit(1)
    }
    // Recover the full image resolution before Python scales to physical units.
    let mask = try objects.generateScaledMaskForImage(forInstances: objects.allInstances, from: handler)
    try CIContext().writePNGRepresentation(of: CIImage(cvPixelBuffer: mask), to: destination,
        format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())
} else {
    print("Vision foreground masks require macOS 14 or newer.")
    exit(1)
}
