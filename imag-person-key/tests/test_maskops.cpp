// Unit tests for the mask post-processing. Run: ./test_maskops
#include "MaskOps.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ipk;

static int failures = 0;
#define CHECK( cond )                                                    \
	do                                                                   \
	{                                                                    \
		if( !( cond ) )                                                  \
		{                                                                \
			std::printf( "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond ); \
			++failures;                                                  \
		}                                                                \
	} while( 0 )

static const int W = 200, H = 100;

static void Rect( std::vector< float >& a, int x0, int y0, int x1, int y1, float v = 1.0f )
{
	for( int y = y0; y < y1; ++y )
		for( int x = x0; x < x1; ++x )
			a[ y * W + x ] = v;
}

static int Px( const std::vector< uint8_t >& m, int x, int y ) { return m[ y * W + x ]; }

int main()
{
	// Scene: big person (60x80) on the left, small person (20x30) in the middle, tiny speck (3x3) on the right.
	std::vector< float > a( W * H, 0.0f );
	Rect( a, 10, 10, 70, 90 );
	Rect( a, 100, 40, 120, 70 );
	Rect( a, 180, 5, 183, 8 );
	std::vector< uint8_t > out( W * H );

	// Labelling
	{
		std::vector< uint8_t > bin( W * H );
		for( int i = 0; i < W * H; ++i )
			bin[ i ] = a[ i ] > 0.5f;
		std::vector< int > lab, areas;
		int n = MaskPostProcessor::LabelComponents( bin.data(), W, H, lab, areas );
		CHECK( n == 3 );
		CHECK( areas.size() == 3 && areas[ 0 ] == 9 && areas[ 1 ] == 60 * 80 && areas[ 2 ] == 20 * 30 ); // row-major scan order
	}

	PostParams p;

	// All people, no size filter: everything stays
	{
		MaskPostProcessor pp;
		p.mode        = PersonMode::All;
		p.minBlobFrac = 0.0f;
		pp.Process( a.data(), W, H, p, out.data() );
		CHECK( Px( out, 40, 50 ) == 255 );
		CHECK( Px( out, 110, 50 ) == 255 );
		CHECK( Px( out, 181, 6 ) == 255 );
		CHECK( Px( out, 150, 50 ) == 0 );
	}
	// All people with min size: speck removed (9 px < 0.1% of 20000 = 20 px)
	{
		MaskPostProcessor pp;
		p.mode        = PersonMode::All;
		p.minBlobFrac = 0.001f;
		pp.Process( a.data(), W, H, p, out.data() );
		CHECK( Px( out, 40, 50 ) == 255 );
		CHECK( Px( out, 110, 50 ) == 255 );
		CHECK( Px( out, 181, 6 ) == 0 );
	}
	// Largest person
	{
		MaskPostProcessor pp;
		p.mode        = PersonMode::Largest;
		p.minBlobFrac = 0.0f;
		pp.Process( a.data(), W, H, p, out.data() );
		CHECK( Px( out, 40, 50 ) == 255 );
		CHECK( Px( out, 110, 50 ) == 0 );
	}
	// Largest two
	{
		MaskPostProcessor pp;
		p.mode = PersonMode::Largest2;
		pp.Process( a.data(), W, H, p, out.data() );
		CHECK( Px( out, 40, 50 ) == 255 );
		CHECK( Px( out, 110, 50 ) == 255 );
		CHECK( Px( out, 181, 6 ) == 0 );
	}
	// Track: lock on to the big person, then a bigger "person" (LED wall copy) appears on the right.
	// Tracking must stay on the original subject.
	{
		MaskPostProcessor pp;
		p.mode = PersonMode::Track;
		std::vector< float > f1( W * H, 0.0f );
		Rect( f1, 10, 10, 50, 90 ); // subject
		pp.Process( f1.data(), W, H, p, out.data() );
		CHECK( Px( out, 30, 50 ) == 255 );

		std::vector< float > f2( W * H, 0.0f );
		Rect( f2, 14, 10, 54, 90 );   // subject moved a bit
		Rect( f2, 100, 0, 195, 100 ); // huge LED-wall copy
		pp.Process( f2.data(), W, H, p, out.data() );
		CHECK( Px( out, 35, 50 ) == 255 );
		CHECK( Px( out, 150, 50 ) == 0 );

		// Largest mode would have jumped to the wall
		MaskPostProcessor pl;
		PostParams q = p;
		q.mode       = PersonMode::Largest;
		pl.Process( f2.data(), W, H, q, out.data() );
		CHECK( Px( out, 150, 50 ) == 255 );
		CHECK( Px( out, 35, 50 ) == 0 );

		// Subject leaves the frame entirely -> re-acquire the largest one
		std::vector< float > f3( W * H, 0.0f );
		Rect( f3, 100, 0, 195, 100 );
		pp.Process( f3.data(), W, H, p, out.data() );
		pp.Process( f3.data(), W, H, p, out.data() );
		CHECK( Px( out, 150, 50 ) == 255 );
	}
	// Soft edges next to a kept person survive the blob filter
	{
		MaskPostProcessor pp;
		std::vector< float > f( W * H, 0.0f );
		Rect( f, 10, 10, 50, 90 );
		Rect( f, 50, 10, 52, 90, 0.2f ); // soft fringe, below the 0.3 blob threshold
		p.mode = PersonMode::Largest;
		pp.Process( f.data(), W, H, p, out.data() );
		CHECK( Px( out, 51, 50 ) == 51 ); // 0.2 * 255
	}
	// Grow / shrink
	{
		MaskPostProcessor pp;
		std::vector< float > f( W * H, 0.0f );
		Rect( f, 50, 30, 100, 70 );
		p.mode        = PersonMode::All;
		p.minBlobFrac = 0.0f;
		p.growPx      = 3;
		pp.Process( f.data(), W, H, p, out.data() );
		CHECK( Px( out, 48, 50 ) == 255 );
		CHECK( Px( out, 46, 50 ) == 0 );
		MaskPostProcessor ps;
		p.growPx = -3;
		ps.Process( f.data(), W, H, p, out.data() );
		CHECK( Px( out, 51, 50 ) == 0 );
		CHECK( Px( out, 54, 50 ) == 255 );
		p.growPx = 0;
	}
	// Stability (temporal smoothing)
	{
		MaskPostProcessor pp;
		std::vector< float > on( W * H, 1.0f ), off( W * H, 0.0f );
		p.stability = 0.5f;
		pp.Process( on.data(), W, H, p, out.data() );
		pp.Process( off.data(), W, H, p, out.data() );
		CHECK( Px( out, 10, 10 ) == 128 );
		p.stability = 0.0f;
	}

	if( failures == 0 )
		std::printf( "all mask tests passed\n" );
	return failures == 0 ? 0 : 1;
}
