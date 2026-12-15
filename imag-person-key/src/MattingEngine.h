#pragma once
// Runs the Robust Video Matting model on a background thread.
// The render thread hands in small RGBA frames and picks up finished masks;
// it never waits for the AI, so Resolume's frame rate is not tied to inference speed.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "MaskOps.h"

namespace ipk
{

enum class EngineState : int
{
	Idle       = 0,
	Loading    = 1,
	RunningGPU = 2,
	RunningCPU = 3, // GPU failed, CPU fallback (slow)
	Failed     = 4
};

enum class ModelChoice : int
{
	Fast    = 0, // RVM MobileNetV3
	Quality = 1  // RVM ResNet50
};

struct EngineConfig
{
	std::string modelDir;           // folder holding the .onnx files (UTF-8)
	std::string modelPrefix;        // e.g. "IMAGPersonKey" -> IMAGPersonKey.rvm_mobilenetv3_fp16.onnx
	std::string ortAssemblyDir;     // Windows: folder with our private DirectML.dll (may be empty)
	bool allowGPU = true;
};

class MattingEngine
{
public:
	MattingEngine();
	~MattingEngine();

	void Start( const EngineConfig& cfg );
	void Stop();

	// Render thread: offer the newest frame. RGBA8, `bottomUp` = first row is the bottom of the image
	// (OpenGL readback order). The mask comes back in the same row order.
	void Submit( const uint8_t* rgba, int w, int h, bool bottomUp, float downsampleRatio );

	// Render thread: returns true and fills `mask` if a newer mask is available than last time.
	bool Fetch( std::vector< uint8_t >& mask, int& w, int& h );

	void SetPostParams( const PostParams& p );
	void SetModel( ModelChoice m );
	void RequestReset();

	EngineState GetState() const { return state.load(); }
	float GetLastInferenceMs() const { return lastMs.load(); }
	// Render thread: pops queued log lines (worker thread must not call into the host directly).
	bool PopLog( std::string& line );

private:
	void WorkerMain();
	bool LoadSession( ModelChoice m );
	void Log( const std::string& s );

	struct Impl;
	std::unique_ptr< Impl > impl;

	EngineConfig config;
	std::thread worker;
	std::atomic< bool > quit{ false };
	std::atomic< EngineState > state{ EngineState::Idle };
	std::atomic< float > lastMs{ 0.0f };
	std::atomic< int > wantedModel{ 0 };
	std::atomic< bool > resetRequested{ false };

	// pending input frame (latest wins)
	std::mutex inMutex;
	std::condition_variable inCv;
	std::vector< uint8_t > inFrame;
	int inW = 0, inH = 0;
	bool inBottomUp = true;
	float inRatio   = 0.5f;
	bool inFresh    = false;

	// finished mask
	std::mutex outMutex;
	std::vector< uint8_t > outMask;
	int outW = 0, outH = 0;
	uint64_t outSeq     = 0;
	uint64_t fetchedSeq = 0;

	std::mutex paramMutex;
	PostParams post;

	std::mutex logMutex;
	std::vector< std::string > logLines;
};

} // namespace ipk
