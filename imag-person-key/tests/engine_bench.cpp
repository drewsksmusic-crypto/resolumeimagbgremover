// Desktop test for the AI engine (CPU only off Windows).
// Usage: engine_bench <model_dir> <frames.rgba> <width> <height> <count> <ratio> <out_dir> [mode]
// frames.rgba: raw RGBA8 frames stored bottom-up (like an OpenGL readback).
// Writes the masks as PGM files (bottom-up rows flipped back upright for viewing).
#include "MattingEngine.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace ipk;

int main( int argc, char** argv )
{
	if( argc < 8 )
	{
		std::printf( "usage: engine_bench model_dir frames.rgba w h count ratio out_dir [personMode]\n" );
		return 2;
	}
	std::string modelDir = argv[ 1 ];
	std::ifstream in( argv[ 2 ], std::ios::binary );
	int w = std::atoi( argv[ 3 ] ), h = std::atoi( argv[ 4 ] ), count = std::atoi( argv[ 5 ] );
	float ratio        = (float)std::atof( argv[ 6 ] );
	std::string outDir = argv[ 7 ];
	int mode           = argc > 8 ? std::atoi( argv[ 8 ] ) : 0;

	MattingEngine engine;
	EngineConfig cfg;
	cfg.modelDir    = modelDir;
	cfg.modelPrefix = "IMAGPersonKey";
	PostParams pp;
	pp.mode = (PersonMode)mode;
	engine.SetPostParams( pp );
	engine.Start( cfg );

	std::vector< uint8_t > frame( (size_t)w * h * 4 ), mask;
	int got = 0;
	for( int i = 0; i < count; ++i )
	{
		in.read( reinterpret_cast< char* >( frame.data() ), frame.size() );
		if( !in )
			break;
		engine.Submit( frame.data(), w, h, true, ratio );
		// wait for this frame's result so every frame gets processed in the test
		int mw = 0, mh = 0;
		auto t0 = std::chrono::steady_clock::now();
		while( !engine.Fetch( mask, mw, mh ) )
		{
			std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
			if( engine.GetState() == EngineState::Failed ||
			    std::chrono::steady_clock::now() - t0 > std::chrono::seconds( 60 ) )
				break;
		}
		std::string line;
		while( engine.PopLog( line ) )
			std::printf( "%s\n", line.c_str() );
		if( engine.GetState() == EngineState::Failed )
		{
			std::printf( "engine failed\n" );
			return 1;
		}
		if( mw != w || mh != h )
		{
			std::printf( "bad mask size %dx%d\n", mw, mh );
			return 1;
		}
		++got;
		char name[ 512 ];
		std::snprintf( name, sizeof( name ), "%s/mask_%03d.pgm", outDir.c_str(), i );
		std::ofstream o( name, std::ios::binary );
		o << "P5\n" << w << " " << h << "\n255\n";
		for( int y = h - 1; y >= 0; --y )
			o.write( reinterpret_cast< const char* >( &mask[ (size_t)y * w ] ), w );
		std::printf( "frame %d: %.1f ms\n", i, engine.GetLastInferenceMs() );
	}
	engine.Stop();
	std::printf( "processed %d frames\n", got );
	return got > 0 ? 0 : 1;
}
