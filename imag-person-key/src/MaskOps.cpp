#include "MaskOps.h"
#include <algorithm>
#include <cmath>

namespace ipk
{

void MaskPostProcessor::Reset()
{
	havePrev = false;
	width = height = 0;
	smoothed.clear();
	prevKeep.clear();
}

// 8-connected component labelling with an explicit stack (no recursion).
// labels: -1 for background, 0..n-1 for components. Returns n.
int MaskPostProcessor::LabelComponents( const uint8_t* binImg, int w, int h, std::vector< int >& lab, std::vector< int >& area )
{
	const int n = w * h;
	lab.assign( n, -1 );
	area.clear();
	std::vector< int > stack;
	stack.reserve( 4096 );
	int count = 0;
	for( int start = 0; start < n; ++start )
	{
		if( !binImg[ start ] || lab[ start ] >= 0 )
			continue;
		int a = 0;
		lab[ start ] = count;
		stack.push_back( start );
		while( !stack.empty() )
		{
			int p = stack.back();
			stack.pop_back();
			++a;
			int x = p % w, y = p / w;
			for( int dy = -1; dy <= 1; ++dy )
			{
				int ny = y + dy;
				if( ny < 0 || ny >= h )
					continue;
				for( int dx = -1; dx <= 1; ++dx )
				{
					int nx = x + dx;
					if( nx < 0 || nx >= w || ( dx == 0 && dy == 0 ) )
						continue;
					int q = ny * w + nx;
					if( binImg[ q ] && lab[ q ] < 0 )
					{
						lab[ q ] = count;
						stack.push_back( q );
					}
				}
			}
		}
		area.push_back( a );
		++count;
	}
	return count;
}

// Separable square max / min filter. O(w*h*radius), fine for the small radii used here.
template< bool IsMax >
static void RankFilter( std::vector< float >& img, int w, int h, int r, std::vector< float >& tmp )
{
	if( r <= 0 )
		return;
	tmp.resize( (size_t)w * h );
	// horizontal: img -> tmp
	for( int y = 0; y < h; ++y )
	{
		const float* row = &img[ (size_t)y * w ];
		float* out       = &tmp[ (size_t)y * w ];
		for( int x = 0; x < w; ++x )
		{
			int x0 = std::max( 0, x - r ), x1 = std::min( w - 1, x + r );
			float v = row[ x0 ];
			for( int i = x0 + 1; i <= x1; ++i )
				v = IsMax ? std::max( v, row[ i ] ) : std::min( v, row[ i ] );
			out[ x ] = v;
		}
	}
	// vertical: tmp -> img
	for( int y = 0; y < h; ++y )
	{
		int y0 = std::max( 0, y - r ), y1 = std::min( h - 1, y + r );
		float* out = &img[ (size_t)y * w ];
		for( int x = 0; x < w; ++x )
		{
			float v = tmp[ (size_t)y0 * w + x ];
			for( int i = y0 + 1; i <= y1; ++i )
			{
				float s = tmp[ (size_t)i * w + x ];
				v       = IsMax ? std::max( v, s ) : std::min( v, s );
			}
			out[ x ] = v;
		}
	}
}

void MaskPostProcessor::MaxFilter( std::vector< float >& img, int w, int h, int r, std::vector< float >& t )
{
	RankFilter< true >( img, w, h, r, t );
}
void MaskPostProcessor::MinFilter( std::vector< float >& img, int w, int h, int r, std::vector< float >& t )
{
	RankFilter< false >( img, w, h, r, t );
}

void MaskPostProcessor::Process( const float* alpha, int w, int h, const PostParams& p, uint8_t* out )
{
	const int n = w * h;
	if( w != width || h != height )
	{
		Reset();
		width  = w;
		height = h;
	}

	// 1. Temporal smoothing (exponential moving average).
	float s = std::min( std::max( p.stability, 0.0f ), 0.95f );
	if( smoothed.size() != (size_t)n || s <= 0.0f )
	{
		smoothed.assign( alpha, alpha + n );
	}
	else
	{
		for( int i = 0; i < n; ++i )
			smoothed[ i ] = smoothed[ i ] * s + alpha[ i ] * ( 1.0f - s );
	}

	work.assign( smoothed.begin(), smoothed.end() );

	// 2. Person filtering by connected blobs.
	const bool needBlobs = p.mode != PersonMode::All || p.minBlobFrac > 0.0f;
	if( needBlobs )
	{
		bin.resize( n );
		for( int i = 0; i < n; ++i )
			bin[ i ] = work[ i ] > 0.3f ? 1 : 0;

		int count   = LabelComponents( bin.data(), w, h, labels, areas );
		int minArea = (int)std::ceil( std::max( 0.0f, p.minBlobFrac ) * n );

		std::vector< char > chosen( count, 0 );
		std::vector< int > order;
		for( int l = 0; l < count; ++l )
			if( areas[ l ] >= minArea && areas[ l ] > 0 )
				order.push_back( l );
		std::sort( order.begin(), order.end(), [ & ]( int a, int b ) { return areas[ a ] > areas[ b ]; } );

		switch( p.mode )
		{
		case PersonMode::All:
			for( int l : order )
				chosen[ l ] = 1;
			break;
		case PersonMode::Largest:
			if( !order.empty() )
				chosen[ order[ 0 ] ] = 1;
			break;
		case PersonMode::Largest2:
			for( size_t i = 0; i < order.size() && i < 2; ++i )
				chosen[ order[ i ] ] = 1;
			break;
		case PersonMode::Track:
		{
			int best = -1;
			if( havePrev && prevKeep.size() == (size_t)n )
			{
				std::vector< int > overlap( count, 0 );
				for( int i = 0; i < n; ++i )
					if( labels[ i ] >= 0 && prevKeep[ i ] )
						overlap[ labels[ i ] ]++;
				int bestOverlap = 0;
				for( int l : order )
					if( overlap[ l ] > bestOverlap )
					{
						bestOverlap = overlap[ l ];
						best        = l;
					}
			}
			if( best < 0 && !order.empty() )
				best = order[ 0 ]; // nothing to follow: start with the largest person
			if( best >= 0 )
				chosen[ best ] = 1;
			break;
		}
		}

		// Build the keep region and widen it a little so soft edges (alpha < 0.3) survive.
		keep.assign( n, 0.0f );
		for( int i = 0; i < n; ++i )
			if( labels[ i ] >= 0 && chosen[ labels[ i ] ] )
				keep[ i ] = 1.0f;
		int edgeR = std::max( 2, w / 150 );
		MaxFilter( keep, w, h, edgeR, tmp );

		for( int i = 0; i < n; ++i )
			work[ i ] *= keep[ i ];

		if( p.mode == PersonMode::Track )
		{
			prevKeep.resize( n );
			bool any = false;
			for( int i = 0; i < n; ++i )
			{
				prevKeep[ i ] = keep[ i ] > 0.5f;
				any |= prevKeep[ i ] != 0;
			}
			// Only keep following someone if they're still there; otherwise re-acquire next frame.
			havePrev = any;
		}
		else
		{
			havePrev = false;
		}
	}
	else
	{
		havePrev = false;
	}

	// 3. Grow / shrink.
	if( p.growPx > 0 )
		MaxFilter( work, w, h, p.growPx, tmp );
	else if( p.growPx < 0 )
		MinFilter( work, w, h, -p.growPx, tmp );

	for( int i = 0; i < n; ++i )
	{
		float v  = std::min( std::max( work[ i ], 0.0f ), 1.0f );
		out[ i ] = (uint8_t)( v * 255.0f + 0.5f );
	}
}

} // namespace ipk
