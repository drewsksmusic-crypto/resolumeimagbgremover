#include "MattingEngine.h"

#include <chrono>
#include <cstring>
#include <fstream>
#include <stdexcept>

// We check the runtime version ourselves instead of letting the C++ wrapper
// dereference a null API pointer (see bundling-native-dependencies-windows.md in the FFGL SDK).
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#undef ORT_API_MANUAL_INIT

#ifdef _WIN32
#	ifndef NOMINMAX
#		define NOMINMAX
#	endif
#	include <windows.h>
#	include <dml_provider_factory.h>
#endif

namespace ipk
{

namespace
{
const char* kInputNames[]  = { "src", "r1i", "r2i", "r3i", "r4i", "downsample_ratio" };
const char* kOutputNames[] = { "pha", "r1o", "r2o", "r3o", "r4o" };

bool FileExists( const std::string& path )
{
	std::ifstream f( path, std::ios::binary );
	return f.good();
}

#ifdef _WIN32
std::wstring Widen( const std::string& s )
{
	if( s.empty() )
		return std::wstring();
	int n = MultiByteToWideChar( CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0 );
	std::wstring w( n, L'\0' );
	MultiByteToWideChar( CP_UTF8, 0, s.c_str(), (int)s.size(), &w[ 0 ], n );
	return w;
}
#endif

std::string JoinPath( const std::string& dir, const std::string& file )
{
	if( dir.empty() )
		return file;
	char last = dir.back();
	if( last == '/' || last == '\\' )
		return dir + file;
#ifdef _WIN32
	return dir + "\\" + file;
#else
	return dir + "/" + file;
#endif
}

struct Candidate
{
	std::string file;
	bool gpu;
};
} // namespace

struct MattingEngine::Impl
{
	const OrtApi* api = nullptr;
	std::unique_ptr< Ort::Env > env;
	std::unique_ptr< Ort::Session > session;
	bool fp16  = false;
	bool onGPU = false;

	std::vector< Candidate > candidates;
	size_t candidateIndex = 0;
	int loadedModel       = -1;

	// recurrent state, fed back every frame
	std::vector< Ort::Value > rec;
	int recW = 0, recH = 0;
	float recRatio = 0.0f;

	std::vector< float > srcF;
	std::vector< Ort::Float16_t > srcH;
	std::vector< float > alpha;
	std::vector< uint8_t > mask;
	MaskPostProcessor post;

	// Every ONNX Runtime object lives behind a pointer and is released on the worker thread.
	// Destroying an Ort:: wrapper calls into the runtime, which is only set up once the worker has
	// started, so a plugin instance that was created and deleted without running (Resolume does
	// this when it scans effects at startup) must hold none of them.
	std::unique_ptr< Ort::MemoryInfo > memInfo;

	void ReleaseOrt()
	{
		session.reset();
		rec.clear();
		memInfo.reset();
		env.reset();
	}

	void ResetRecurrent()
	{
		rec.clear();
		for( int i = 0; i < 4; ++i )
		{
			int64_t shape[ 4 ] = { 1, 1, 1, 1 };
			if( fp16 )
			{
				Ort::AllocatorWithDefaultOptions alloc;
				Ort::Value v = Ort::Value::CreateTensor< Ort::Float16_t >( alloc, shape, 4 );
				*v.GetTensorMutableData< Ort::Float16_t >() = Ort::Float16_t( 0.0f );
				rec.push_back( std::move( v ) );
			}
			else
			{
				Ort::AllocatorWithDefaultOptions alloc;
				Ort::Value v = Ort::Value::CreateTensor< float >( alloc, shape, 4 );
				*v.GetTensorMutableData< float >() = 0.0f;
				rec.push_back( std::move( v ) );
			}
		}
		post.Reset();
	}
};

MattingEngine::MattingEngine() :
	impl( new Impl() )
{
}

MattingEngine::~MattingEngine()
{
	Stop();
}

void MattingEngine::Log( const std::string& s )
{
	std::lock_guard< std::mutex > lock( logMutex );
	if( logLines.size() < 64 )
		logLines.push_back( "IMAG Person Key: " + s );
}

bool MattingEngine::PopLog( std::string& line )
{
	std::lock_guard< std::mutex > lock( logMutex );
	if( logLines.empty() )
		return false;
	line = logLines.front();
	logLines.erase( logLines.begin() );
	return true;
}

void MattingEngine::Start( const EngineConfig& cfg )
{
	Stop();
	config = cfg;
	quit   = false;
	state  = EngineState::Loading;
	worker = std::thread( &MattingEngine::WorkerMain, this );
}

void MattingEngine::Stop()
{
	if( worker.joinable() )
	{
		{
			std::lock_guard< std::mutex > lock( inMutex );
			quit = true;
		}
		inCv.notify_all();
		worker.join();
	}
	state = EngineState::Idle;
}

void MattingEngine::Submit( const uint8_t* rgba, int w, int h, bool bottomUp, float ratio )
{
	{
		std::lock_guard< std::mutex > lock( inMutex );
		inFrame.assign( rgba, rgba + (size_t)w * h * 4 );
		inW        = w;
		inH        = h;
		inBottomUp = bottomUp;
		inRatio    = ratio;
		inFresh    = true;
	}
	inCv.notify_one();
}

bool MattingEngine::Fetch( std::vector< uint8_t >& m, int& w, int& h )
{
	std::lock_guard< std::mutex > lock( outMutex );
	if( outSeq == fetchedSeq )
		return false;
	fetchedSeq = outSeq;
	m          = outMask;
	w          = outW;
	h          = outH;
	return true;
}

void MattingEngine::SetPostParams( const PostParams& p )
{
	std::lock_guard< std::mutex > lock( paramMutex );
	post = p;
}

void MattingEngine::SetModel( ModelChoice m )
{
	wantedModel = (int)m;
}

void MattingEngine::RequestReset()
{
	resetRequested = true;
}

bool MattingEngine::LoadSession( ModelChoice m )
{
	Impl& I = *impl;
	I.session.reset();
	I.rec.clear();

	const std::string& pre = config.modelPrefix;
	const std::string mbv3_16 = pre + ".rvm_mobilenetv3_fp16.onnx";
	const std::string mbv3_32 = pre + ".rvm_mobilenetv3_fp32.onnx";
	const std::string r50_16  = pre + ".rvm_resnet50_fp16.onnx";
	const std::string r50_32  = pre + ".rvm_resnet50_fp32.onnx";

	// Build the list of things to try, best first. If one fails to load or to run we move to the next.
	if( I.loadedModel != (int)m || I.candidates.empty() )
	{
		I.candidates.clear();
		I.candidateIndex = 0;
		if( config.allowGPU )
		{
			if( m == ModelChoice::Quality )
			{
				I.candidates.push_back( { r50_16, true } );
				I.candidates.push_back( { r50_32, true } );
			}
			I.candidates.push_back( { mbv3_16, true } );
			I.candidates.push_back( { mbv3_32, true } );
		}
		I.candidates.push_back( { mbv3_32, false } ); // CPU fallback
		I.loadedModel = (int)m;
	}

	for( ; I.candidateIndex < I.candidates.size(); ++I.candidateIndex )
	{
		const Candidate& c = I.candidates[ I.candidateIndex ];
		std::string path   = JoinPath( config.modelDir, c.file );
		if( !FileExists( path ) )
			continue; // optional model not shipped: skip quietly
		try
		{
			Ort::SessionOptions so;
			so.SetGraphOptimizationLevel( GraphOptimizationLevel::ORT_ENABLE_ALL );
			if( c.gpu )
			{
#ifdef _WIN32
				// DirectML needs these two settings.
				so.DisableMemPattern();
				so.SetExecutionMode( ExecutionMode::ORT_SEQUENTIAL );
				const OrtDmlApi* dml = nullptr;
				Ort::ThrowOnError( I.api->GetExecutionProviderApi( "DML", ORT_API_VERSION, reinterpret_cast< const void** >( &dml ) ) );
				if( !dml )
					throw std::runtime_error( "DirectML provider not available" );
				OrtDmlDeviceOptions devOpts;
				devOpts.Preference = OrtDmlPerformancePreference::HighPerformance; // pick the discrete GPU on laptops
				devOpts.Filter     = OrtDmlDeviceFilter::Gpu;
				Ort::ThrowOnError( dml->SessionOptionsAppendExecutionProvider_DML2( so, &devOpts ) );
#else
				continue; // no GPU path on this platform (test builds only)
#endif
			}
			else
			{
				so.SetIntraOpNumThreads( 4 );
			}

#ifdef _WIN32
			std::wstring wpath = Widen( path );
			I.session.reset( new Ort::Session( *I.env, wpath.c_str(), so ) );
#else
			I.session.reset( new Ort::Session( *I.env, path.c_str(), so ) );
#endif
			auto info = I.session->GetInputTypeInfo( 0 ).GetTensorTypeAndShapeInfo();
			I.fp16    = info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
			I.onGPU   = c.gpu;
			I.recW = I.recH = 0;
			Log( std::string( "loaded " ) + c.file + ( c.gpu ? " on GPU (DirectML)" : " on CPU (slow fallback)" ) );
			state = c.gpu ? EngineState::RunningGPU : EngineState::RunningCPU;
			return true;
		}
		catch( const std::exception& e )
		{
			Log( std::string( "could not load " ) + c.file + ( c.gpu ? " on GPU: " : " on CPU: " ) + e.what() );
			I.session.reset();
		}
	}
	state = EngineState::Failed;
	Log( "no model could be loaded. Check that the .onnx files are next to the plugin." );
	return false;
}

void MattingEngine::WorkerMain()
{
	Impl& I = *impl;

	// Make sure the runtime we got is at least as new as the headers we were built with.
	I.api = OrtGetApiBase()->GetApi( ORT_API_VERSION );
	if( !I.api )
	{
		Log( std::string( "ONNX Runtime is too old (got " ) + OrtGetApiBase()->GetVersionString() + "). The IMAGPersonKey.Ort folder is probably missing or not being used." );
		state = EngineState::Failed;
		return;
	}
	Ort::InitApi( I.api );
	Log( std::string( "using ONNX Runtime " ) + OrtGetApiBase()->GetVersionString() );

#ifdef _WIN32
	// ONNX Runtime loads DirectML.dll by bare name. Load ours first by full path so the old copy in
	// System32 is not picked up instead. If the host already has a DirectML loaded, that one is used.
	if( !config.ortAssemblyDir.empty() )
	{
		std::wstring dmlPath = Widen( JoinPath( config.ortAssemblyDir, "DirectML.dll" ) );
		if( !LoadLibraryExW( dmlPath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH ) )
			Log( "could not preload bundled DirectML.dll, using the system copy" );
	}
#endif

	try
	{
		I.env.reset( new Ort::Env( ORT_LOGGING_LEVEL_WARNING, "IMAGPersonKey" ) );
		I.memInfo.reset( new Ort::MemoryInfo( Ort::MemoryInfo::CreateCpu( OrtArenaAllocator, OrtMemTypeDefault ) ) );
	}
	catch( const std::exception& e )
	{
		Log( std::string( "ONNX Runtime failed to start: " ) + e.what() );
		I.ReleaseOrt();
		state = EngineState::Failed;
		return;
	}

	int currentModel = -1;
	std::vector< uint8_t > frame;

	while( true )
	{
		int w = 0, h = 0;
		bool bottomUp = true;
		float ratio   = 0.5f;
		{
			std::unique_lock< std::mutex > lock( inMutex );
			inCv.wait( lock, [ & ] { return quit.load() || inFresh; } );
			if( quit )
				break;
			frame.swap( inFrame );
			w        = inW;
			h        = inH;
			bottomUp = inBottomUp;
			ratio    = inRatio;
			inFresh  = false;
		}

		int want = wantedModel.load();
		if( want != currentModel )
		{
			state = EngineState::Loading;
			I.candidates.clear();
			if( !LoadSession( (ModelChoice)want ) )
			{
				currentModel = want; // don't retry every frame; a model change or restart retries
				continue;
			}
			currentModel = want;
		}
		if( !I.session )
			continue;

		if( resetRequested.exchange( false ) || w != I.recW || h != I.recH || ratio != I.recRatio || I.rec.empty() )
		{
			I.ResetRecurrent();
			I.recW     = w;
			I.recH     = h;
			I.recRatio = ratio;
		}

		// RGBA8 -> NCHW RGB in [0,1], flipped upright for the model.
		const size_t plane = (size_t)w * h;
		if( I.fp16 )
			I.srcH.resize( plane * 3 );
		else
			I.srcF.resize( plane * 3 );
		for( int y = 0; y < h; ++y )
		{
			int srcRow       = bottomUp ? ( h - 1 - y ) : y;
			const uint8_t* p = &frame[ (size_t)srcRow * w * 4 ];
			size_t o         = (size_t)y * w;
			for( int x = 0; x < w; ++x, p += 4 )
			{
				float r = p[ 0 ] * ( 1.0f / 255.0f ), g = p[ 1 ] * ( 1.0f / 255.0f ), b = p[ 2 ] * ( 1.0f / 255.0f );
				if( I.fp16 )
				{
					I.srcH[ o + x ]             = Ort::Float16_t( r );
					I.srcH[ plane + o + x ]     = Ort::Float16_t( g );
					I.srcH[ 2 * plane + o + x ] = Ort::Float16_t( b );
				}
				else
				{
					I.srcF[ o + x ]             = r;
					I.srcF[ plane + o + x ]     = g;
					I.srcF[ 2 * plane + o + x ] = b;
				}
			}
		}

		try
		{
			int64_t srcShape[ 4 ] = { 1, 3, h, w };
			int64_t ratioShape[ 1 ] = { 1 };
			float ratioVal = ratio;
			std::vector< Ort::Value > inputs;
			if( I.fp16 )
				inputs.push_back( Ort::Value::CreateTensor< Ort::Float16_t >( *I.memInfo, I.srcH.data(), I.srcH.size(), srcShape, 4 ) );
			else
				inputs.push_back( Ort::Value::CreateTensor< float >( *I.memInfo, I.srcF.data(), I.srcF.size(), srcShape, 4 ) );
			for( auto& r : I.rec )
				inputs.push_back( std::move( r ) );
			inputs.push_back( Ort::Value::CreateTensor< float >( *I.memInfo, &ratioVal, 1, ratioShape, 1 ) );

			auto t0 = std::chrono::steady_clock::now();
			auto outputs = I.session->Run( Ort::RunOptions{ nullptr }, kInputNames, inputs.data(), inputs.size(), kOutputNames, 5 );
			auto t1 = std::chrono::steady_clock::now();
			lastMs = std::chrono::duration< float, std::milli >( t1 - t0 ).count();

			// alpha out (upright), then post-process
			I.alpha.resize( plane );
			if( I.fp16 )
			{
				const Ort::Float16_t* a = outputs[ 0 ].GetTensorData< Ort::Float16_t >();
				for( size_t i = 0; i < plane; ++i )
					I.alpha[ i ] = a[ i ].ToFloat();
			}
			else
			{
				const float* a = outputs[ 0 ].GetTensorData< float >();
				std::memcpy( I.alpha.data(), a, plane * sizeof( float ) );
			}

			I.rec.clear();
			for( int i = 1; i < 5; ++i )
				I.rec.push_back( std::move( outputs[ i ] ) );

			PostParams pp;
			{
				std::lock_guard< std::mutex > lock( paramMutex );
				pp = post;
			}
			I.mask.resize( plane );
			I.post.Process( I.alpha.data(), w, h, pp, I.mask.data() );

			// publish, flipped back to the caller's row order
			{
				std::lock_guard< std::mutex > lock( outMutex );
				outMask.resize( plane );
				for( int y = 0; y < h; ++y )
				{
					int dstRow = bottomUp ? ( h - 1 - y ) : y;
					std::memcpy( &outMask[ (size_t)dstRow * w ], &I.mask[ (size_t)y * w ], (size_t)w );
				}
				outW = w;
				outH = h;
				++outSeq;
			}
		}
		catch( const std::exception& e )
		{
			Log( std::string( "inference failed: " ) + e.what() + " - trying the next option" );
			I.rec.clear();
			++I.candidateIndex;
			if( !LoadSession( (ModelChoice)currentModel ) )
				I.session.reset();
		}
	}

	I.ReleaseOrt();
}

} // namespace ipk
