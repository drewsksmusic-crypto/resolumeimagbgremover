#pragma once
// Post-processing for the person matte produced by the AI model.
// Pure C++ with no OpenGL or ONNX dependencies so it can be unit tested on any OS.

#include <cstdint>
#include <vector>

namespace ipk
{

enum class PersonMode : int
{
	All      = 0, // keep every detected person
	Largest  = 1, // keep only the biggest person
	Largest2 = 2, // keep the two biggest people
	Track    = 3  // lock on to one person and follow them frame to frame
};

struct PostParams
{
	PersonMode mode    = PersonMode::All;
	float minBlobFrac  = 0.005f; // blobs smaller than this fraction of the frame are dropped
	int growPx         = 0;      // >0 grows the matte, <0 shrinks it (pixels at mask resolution)
	float stability    = 0.0f;   // 0..0.95, temporal smoothing (higher = steadier but laggier)
};

class MaskPostProcessor
{
public:
	// Forget all temporal state (tracked subject, smoothing history).
	void Reset();

	// alpha:  w*h floats in [0,1], row-major, any row order (output keeps the same order)
	// out:    w*h bytes, 0..255
	void Process( const float* alpha, int w, int h, const PostParams& params, uint8_t* out );

	// Exposed for tests.
	static int LabelComponents( const uint8_t* bin, int w, int h, std::vector< int >& labels, std::vector< int >& areas );
	static void MaxFilter( std::vector< float >& img, int w, int h, int radius, std::vector< float >& tmp );
	static void MinFilter( std::vector< float >& img, int w, int h, int radius, std::vector< float >& tmp );

private:
	int width = 0, height = 0;
	std::vector< float > smoothed;   // temporally smoothed alpha
	std::vector< uint8_t > prevKeep; // last frame's kept region (for Track mode)
	bool havePrev = false;

	// scratch
	std::vector< uint8_t > bin;
	std::vector< int > labels;
	std::vector< int > areas;
	std::vector< float > keep;
	std::vector< float > work;
	std::vector< float > tmp;
};

} // namespace ipk
