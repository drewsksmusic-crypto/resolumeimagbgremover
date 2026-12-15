#include "IMAGPersonKey.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ffglex/FFGLScopedFBOBinding.h>

#include "Platform.h"

using namespace ffglex;

#define IPK_NAME "IMAGPersonKey"

enum ParamID : FFUInt32
{
	PID_OUTPUT = 0,
	PID_MODEL,
	PID_RESOLUTION,
	PID_THRESHOLD,
	PID_SOFTNESS,
	PID_GROW,
	PID_STABILITY,
	PID_PEOPLE,
	PID_MINSIZE,
	PID_CROP_L,
	PID_CROP_R,
	PID_CROP_T,
	PID_CROP_B,
	PID_FEATHER,
	PID_INVERT,
	PID_LOWLATENCY,
	PID_RESET,
	PID_COUNT
};

static CFFGLPluginInfo PluginInfo(
	PluginFactory< IMAGPersonKey >,
	"IPKY",            // unique 4-char id
	"IMAG Person Key", // name (max 16 chars)
	2,                 // FFGL API major
	1,                 // FFGL API minor
	1,                 // plugin major version
	0,                 // plugin minor version
	FF_EFFECT,
	"Removes the background behind people in a live camera feed using AI (Robust Video Matting).",
	"IMAG Person Key - uses RobustVideoMatting (GPL-3.0) and ONNX Runtime + DirectML" );

// ---------------------------------------------------------------------------------------------
// Shaders

static const char kVertexShader[] = R"(#version 410 core
uniform vec2 MaxUV;
layout( location = 0 ) in vec4 vPosition;
layout( location = 1 ) in vec2 vUV;
out vec2 uv;    // into the host texture (scaled by MaxUV)
out vec2 uv01;  // 0..1 across the image
void main()
{
	gl_Position = vPosition;
	uv   = vUV * MaxUV;
	uv01 = vUV;
}
)";

// Downscale the camera image for the AI. 4 bilinear taps = a cheap box filter, so small text and
// LED pixels don't alias into noise.
static const char kDownFragment[] = R"(#version 410 core
uniform sampler2D InputTexture;
uniform vec2 TapOffset; // quarter of a destination pixel, in input-texture UV units
in vec2 uv;
in vec2 uv01;
out vec4 fragColor;
vec3 tap( vec2 p )
{
	vec4 c = texture( InputTexture, p );
	return c.a > 0.0 ? c.rgb / c.a : vec3( 0.0 );
}
void main()
{
	vec3 c = tap( uv + vec2( -TapOffset.x, -TapOffset.y ) ) +
	         tap( uv + vec2(  TapOffset.x, -TapOffset.y ) ) +
	         tap( uv + vec2( -TapOffset.x,  TapOffset.y ) ) +
	         tap( uv + vec2(  TapOffset.x,  TapOffset.y ) );
	fragColor = vec4( c * 0.25, 1.0 );
}
)";

static const char kCompFragment[] = R"(#version 410 core
uniform sampler2D InputTexture;
uniform sampler2D MaskTexture;
uniform int   HasMask;
uniform int   Mode;       // 0 cutout, 1 mask, 2 setup overlay
uniform int   Status;     // 0 idle, 1 loading, 2 gpu, 3 cpu, 4 failed
uniform float Threshold;
uniform float Softness;
uniform vec4  Crop;       // left, right, top, bottom (fraction of the frame)
uniform float Feather;
uniform int   Invert;
uniform vec2  Aspect;     // (width/height, 1)
in vec2 uv;
in vec2 uv01;
out vec4 fragColor;

float cropEdge( float crop, float x )
{
	if( crop <= 0.0 )
		return 1.0;
	return smoothstep( crop, crop + Feather, x );
}

void main()
{
	vec4 c = texture( InputTexture, uv );

	float m = HasMask == 1 ? texture( MaskTexture, uv01 ).r : 1.0;
	float lo = Threshold - Softness * 0.5;
	float hi = Threshold + Softness * 0.5;
	float a = HasMask == 1 ? clamp( ( m - lo ) / max( hi - lo, 0.0001 ), 0.0, 1.0 ) : 1.0;
	if( Invert == 1 && HasMask == 1 )
		a = 1.0 - a;

	// garbage matte: uv01.y = 0 is the bottom of the image
	float cm = cropEdge( Crop.x, uv01.x ) * cropEdge( Crop.y, 1.0 - uv01.x ) *
	           cropEdge( Crop.z, 1.0 - uv01.y ) * cropEdge( Crop.w, uv01.y );
	a *= cm;

	if( Mode == 1 )
	{
		fragColor = vec4( vec3( a ), 1.0 );
	}
	else if( Mode == 2 )
	{
		// Setup view: removed areas are darkened and tinted red, the crop box is drawn in cyan,
		// and a small status light sits in the top-left corner.
		vec3 removed = c.rgb * 0.3 + vec3( 0.35, 0.0, 0.0 ) * c.a;
		vec3 col = mix( removed, c.rgb, a );
		float onCropLine = 0.0;
		vec2 px = fwidth( uv01 ) * 1.5;
		if( Crop.x > 0.0 && abs( uv01.x - Crop.x ) < px.x ) onCropLine = 1.0;
		if( Crop.y > 0.0 && abs( ( 1.0 - uv01.x ) - Crop.y ) < px.x ) onCropLine = 1.0;
		if( Crop.z > 0.0 && abs( ( 1.0 - uv01.y ) - Crop.z ) < px.y ) onCropLine = 1.0;
		if( Crop.w > 0.0 && abs( uv01.y - Crop.w ) < px.y ) onCropLine = 1.0;
		col = mix( col, vec3( 0.0, 1.0, 1.0 ) * c.a, onCropLine );

		vec2 d = ( uv01 - vec2( 0.03, 0.95 ) ) * Aspect;
		if( length( d ) < 0.02 )
		{
			vec3 light = vec3( 0.5 );
			if( Status == 1 ) light = vec3( 1.0, 0.85, 0.0 ); // loading: yellow
			if( Status == 2 ) light = vec3( 0.0, 0.9, 0.2 );  // GPU: green
			if( Status == 3 ) light = vec3( 1.0, 0.45, 0.0 ); // CPU fallback: orange
			if( Status == 4 ) light = vec3( 1.0, 0.0, 0.0 );  // failed: red
			col = light;
			fragColor = vec4( col, 1.0 );
			return;
		}
		fragColor = vec4( col, c.a );
	}
	else
	{
		// input is premultiplied, so scaling everything by a keeps it premultiplied
		fragColor = c * a;
	}
}
)";

// ---------------------------------------------------------------------------------------------
// Helpers

struct ResolutionPreset
{
	int width;
	float ratio; // RVM downsample_ratio: how much the model shrinks the frame internally
};
static const ResolutionPreset kResolutions[] = {
	{ 640, 0.5f },   // Low
	{ 960, 0.4f },   // Medium
	{ 1280, 0.375f } // High
};

// ---------------------------------------------------------------------------------------------

IMAGPersonKey::IMAGPersonKey()
{
	SetMinInputs( 1 );
	SetMaxInputs( 1 );

	SetOptionParamInfo( PID_OUTPUT, "Output", 3, output );
	SetParamElementInfo( PID_OUTPUT, 0, "Cutout", 0.0f );
	SetParamElementInfo( PID_OUTPUT, 1, "Mask Only", 1.0f );
	SetParamElementInfo( PID_OUTPUT, 2, "Setup View", 2.0f );

	SetOptionParamInfo( PID_MODEL, "AI Model", 2, model );
	SetParamElementInfo( PID_MODEL, 0, "Fast", 0.0f );
	SetParamElementInfo( PID_MODEL, 1, "Quality", 1.0f );

	SetOptionParamInfo( PID_RESOLUTION, "AI Resolution", 3, resolution );
	SetParamElementInfo( PID_RESOLUTION, 0, "Low", 0.0f );
	SetParamElementInfo( PID_RESOLUTION, 1, "Medium", 1.0f );
	SetParamElementInfo( PID_RESOLUTION, 2, "High", 2.0f );

	SetParamInfo( PID_THRESHOLD, "Threshold", FF_TYPE_STANDARD, threshold );
	SetParamInfo( PID_SOFTNESS, "Edge Softness", FF_TYPE_STANDARD, softness );
	SetParamInfo( PID_GROW, "Grow / Shrink", FF_TYPE_INTEGER, grow );
	SetParamRange( PID_GROW, -10.0f, 10.0f );
	SetParamInfo( PID_STABILITY, "Stability", FF_TYPE_STANDARD, stability );
	SetParamRange( PID_STABILITY, 0.0f, 0.9f );
	SetParamGroup( PID_THRESHOLD, "Matte" );
	SetParamGroup( PID_SOFTNESS, "Matte" );
	SetParamGroup( PID_GROW, "Matte" );
	SetParamGroup( PID_STABILITY, "Matte" );

	SetOptionParamInfo( PID_PEOPLE, "People", 4, people );
	SetParamElementInfo( PID_PEOPLE, 0, "All People", 0.0f );
	SetParamElementInfo( PID_PEOPLE, 1, "Largest Person", 1.0f );
	SetParamElementInfo( PID_PEOPLE, 2, "Largest Two", 2.0f );
	SetParamElementInfo( PID_PEOPLE, 3, "Track Subject", 3.0f );
	SetParamInfo( PID_MINSIZE, "Min Person Size %", FF_TYPE_STANDARD, minSize );
	SetParamRange( PID_MINSIZE, 0.0f, 10.0f );
	SetParamGroup( PID_PEOPLE, "People" );
	SetParamGroup( PID_MINSIZE, "People" );

	SetParamInfo( PID_CROP_L, "Crop Left", FF_TYPE_STANDARD, cropL );
	SetParamInfo( PID_CROP_R, "Crop Right", FF_TYPE_STANDARD, cropR );
	SetParamInfo( PID_CROP_T, "Crop Top", FF_TYPE_STANDARD, cropT );
	SetParamInfo( PID_CROP_B, "Crop Bottom", FF_TYPE_STANDARD, cropB );
	SetParamInfo( PID_FEATHER, "Crop Feather", FF_TYPE_STANDARD, feather );
	SetParamRange( PID_FEATHER, 0.0f, 0.25f );
	for( FFUInt32 id : { PID_CROP_L, PID_CROP_R, PID_CROP_T, PID_CROP_B, PID_FEATHER } )
		SetParamGroup( id, "Crop" );

	SetParamInfo( PID_INVERT, "Invert", FF_TYPE_BOOLEAN, false );
	SetParamInfo( PID_LOWLATENCY, "Low Latency", FF_TYPE_BOOLEAN, true );
	SetParamInfo( PID_RESET, "Reset AI", FF_TYPE_EVENT, false );

	FFGLLog::LogToHost( "IMAG Person Key created" );
}

IMAGPersonKey::~IMAGPersonKey()
{
	engine.Stop();
}

FFResult IMAGPersonKey::InitGL( const FFGLViewportStruct* vp )
{
	if( !downShader.Compile( kVertexShader, kDownFragment ) || !compShader.Compile( kVertexShader, kCompFragment ) || !quad.Initialise() )
	{
		DeInitGL();
		return FF_FAIL;
	}

	if( !engineStarted )
	{
		std::string dir = ipk::PluginDirectory();
		ipk::EngineConfig cfg;
		cfg.modelDir    = dir;
		cfg.modelPrefix = IPK_NAME;
#ifdef _WIN32
		cfg.ortAssemblyDir = dir.empty() ? std::string() : dir + "\\" IPK_NAME ".Ort";
#endif
		engine.SetModel( (ipk::ModelChoice)(int)model );
		PushParamsToEngine();
		engine.Start( cfg );
		engineStarted = true;
		FFGLLog::LogToHost( ( "IMAG Person Key: loading models from " + dir ).c_str() );
	}

	return CFFGLPlugin::InitGL( vp );
}

FFResult IMAGPersonKey::DeInitGL()
{
	downShader.FreeGLResources();
	compShader.FreeGLResources();
	quad.Release();
	downFBO.Release();
	downW = downH = 0;
	ReleasePBOs();
	if( maskTex )
	{
		glDeleteTextures( 1, &maskTex );
		maskTex = 0;
	}
	maskW = maskH = 0;
	haveMask      = false;
	return FF_SUCCESS;
}

void IMAGPersonKey::ReleasePBOs()
{
	for( int i = 0; i < kNumPBO; ++i )
	{
		if( fence[ i ] )
			glDeleteSync( fence[ i ] );
		fence[ i ] = nullptr;
		if( pbo[ i ] )
			glDeleteBuffers( 1, &pbo[ i ] );
		pbo[ i ]  = 0;
		pboW[ i ] = pboH[ i ] = 0;
	}
	pboWrite = 0;
}

bool IMAGPersonKey::EnsureDownFBO( int w, int h )
{
	if( w == downW && h == downH )
		return true;
	downFBO.Release();
	downW = downH = 0;
	if( !downFBO.Initialise( w, h, GL_RGBA8 ) )
		return false;
	downW = w;
	downH = h;
	return true;
}

void IMAGPersonKey::PushParamsToEngine()
{
	ipk::PostParams p;
	p.mode        = (ipk::PersonMode)std::min( 3, std::max( 0, (int)std::lround( people ) ) );
	p.minBlobFrac = std::max( 0.0f, minSize ) / 100.0f;
	p.growPx      = (int)std::lround( grow );
	p.stability   = stability;
	engine.SetPostParams( p );
}

// Shrinks the camera frame on the GPU and starts an asynchronous copy to system memory.
// The copy from a previous frame (normally the last one) is handed to the AI thread.
void IMAGPersonKey::Readback( const FFGLTextureStruct& input )
{
	int preset        = std::min( 2, std::max( 0, (int)std::lround( resolution ) ) );
	int targetW       = kResolutions[ preset ].width;
	float ratio       = kResolutions[ preset ].ratio;
	int inW           = (int)input.Width;
	int inH           = (int)input.Height;
	if( inW <= 0 || inH <= 0 )
		return;
	int dw = std::min( targetW, inW );
	int dh = std::max( 2, (int)std::lround( (double)dw * inH / inW ) );
	dw &= ~1;
	dh &= ~1;
	if( dw < 32 || dh < 32 || !EnsureDownFBO( dw, dh ) )
		return;

	GLint savedViewport[ 4 ];
	glGetIntegerv( GL_VIEWPORT, savedViewport );

	{
		ScopedFBOBinding fboBinding( downFBO.GetGLID(), ScopedFBOBinding::RB_REVERT );
		glViewport( 0, 0, dw, dh );

		{
			ScopedShaderBinding shaderBinding( downShader.GetGLID() );
			ScopedSamplerActivation activate( 0 );
			Scoped2DTextureBinding tex( input.Handle );
			FFGLTexCoords maxUV = GetMaxGLTexCoords( input );
			downShader.Set( "InputTexture", 0 );
			downShader.Set( "MaxUV", maxUV.s, maxUV.t );
			downShader.Set( "TapOffset", 0.25f * maxUV.s / dw, 0.25f * maxUV.t / dh );
			quad.Draw();
		}

		// Start the async copy for this frame.
		int slot = pboWrite;
		if( fence[ slot ] )
		{
			glDeleteSync( fence[ slot ] );
			fence[ slot ] = nullptr;
		}
		if( !pbo[ slot ] )
			glGenBuffers( 1, &pbo[ slot ] );
		glBindBuffer( GL_PIXEL_PACK_BUFFER, pbo[ slot ] );
		if( pboW[ slot ] != dw || pboH[ slot ] != dh )
		{
			glBufferData( GL_PIXEL_PACK_BUFFER, (GLsizeiptr)dw * dh * 4, nullptr, GL_STREAM_READ );
			pboW[ slot ] = dw;
			pboH[ slot ] = dh;
		}
		glPixelStorei( GL_PACK_ALIGNMENT, 4 );
		glReadPixels( 0, 0, dw, dh, GL_RGBA, GL_UNSIGNED_BYTE, nullptr );
		glBindBuffer( GL_PIXEL_PACK_BUFFER, 0 );
		fence[ slot ]    = glFenceSync( GL_SYNC_GPU_COMMANDS_COMPLETE, 0 );
		pboRatio[ slot ] = ratio;
		pboWrite         = ( slot + 1 ) % kNumPBO;
	}

	glViewport( savedViewport[ 0 ], savedViewport[ 1 ], savedViewport[ 2 ], savedViewport[ 3 ] );

	// Hand the newest finished copy to the AI thread. Normally that's last frame's copy, so we never
	// stall Resolume. In Low Latency mode we briefly wait for this frame's copy instead (saves a frame).
	int newestSlot = ( pboWrite - 1 + kNumPBO ) % kNumPBO; // the one just queued
	const bool lowLat = lowLatency > 0.5f;
	for( int k = lowLat ? 0 : 1; k < kNumPBO; ++k )
	{
		int s = ( newestSlot - k + kNumPBO ) % kNumPBO;
		if( !fence[ s ] )
			continue;
		GLenum r = k == 0 ? glClientWaitSync( fence[ s ], GL_SYNC_FLUSH_COMMANDS_BIT, 4000000 ) // up to 4 ms
		                  : glClientWaitSync( fence[ s ], 0, 0 );
		if( r != GL_ALREADY_SIGNALED && r != GL_CONDITION_SATISFIED )
			continue;

		glBindBuffer( GL_PIXEL_PACK_BUFFER, pbo[ s ] );
		const void* data = glMapBufferRange( GL_PIXEL_PACK_BUFFER, 0, (GLsizeiptr)pboW[ s ] * pboH[ s ] * 4, GL_MAP_READ_BIT );
		if( data )
		{
			engine.Submit( static_cast< const uint8_t* >( data ), pboW[ s ], pboH[ s ], true, pboRatio[ s ] );
			glUnmapBuffer( GL_PIXEL_PACK_BUFFER );
		}
		glBindBuffer( GL_PIXEL_PACK_BUFFER, 0 );

		// this copy and anything older is now stale
		for( int j = k; j < kNumPBO; ++j )
		{
			int o = ( newestSlot - j + kNumPBO ) % kNumPBO;
			if( fence[ o ] )
			{
				glDeleteSync( fence[ o ] );
				fence[ o ] = nullptr;
			}
		}
		break;
	}
}

void IMAGPersonKey::UploadMaskIfNew()
{
	int w = 0, h = 0;
	if( !engine.Fetch( maskBuf, w, h ) || w <= 0 || h <= 0 )
		return;

	if( !maskTex )
	{
		glGenTextures( 1, &maskTex );
		Scoped2DTextureBinding tex( maskTex );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE );
		maskW = maskH = 0;
	}

	Scoped2DTextureBinding tex( maskTex );
	glPixelStorei( GL_UNPACK_ALIGNMENT, 1 );
	if( w != maskW || h != maskH )
	{
		glTexImage2D( GL_TEXTURE_2D, 0, GL_R8, w, h, 0, GL_RED, GL_UNSIGNED_BYTE, maskBuf.data() );
		maskW = w;
		maskH = h;
	}
	else
	{
		glTexSubImage2D( GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_UNSIGNED_BYTE, maskBuf.data() );
	}
	glPixelStorei( GL_UNPACK_ALIGNMENT, 4 );
	haveMask = true;
}

FFResult IMAGPersonKey::ProcessOpenGL( ProcessOpenGLStruct* pGL )
{
	if( pGL->numInputTextures < 1 || pGL->inputTextures[ 0 ] == nullptr )
		return FF_FAIL;
	const FFGLTextureStruct& input = *pGL->inputTextures[ 0 ];

	std::string line;
	while( engine.PopLog( line ) )
		FFGLLog::LogToHost( line.c_str() );

	ipk::EngineState st = engine.GetState();
	// Keep feeding frames even after a failure so that switching the AI Model retries the load.
	if( st != ipk::EngineState::Idle )
		Readback( input );
	UploadMaskIfNew();

	// Restore the host's framebuffer for the final draw.
	glBindFramebuffer( GL_FRAMEBUFFER, pGL->HostFBO );

	// If the AI isn't producing masks (still loading, or it failed) pass the camera through untouched
	// rather than going black mid-show.
	bool useMask = haveMask && st != ipk::EngineState::Failed;

	ScopedShaderBinding shaderBinding( compShader.GetGLID() );
	ScopedSamplerActivation activate0( 0 );
	Scoped2DTextureBinding tex0( input.Handle );
	ScopedSamplerActivation activate1( 1 );
	Scoped2DTextureBinding tex1( useMask ? maskTex : 0 );

	FFGLTexCoords maxUV = GetMaxGLTexCoords( input );
	compShader.Set( "InputTexture", 0 );
	compShader.Set( "MaskTexture", 1 );
	compShader.Set( "MaxUV", maxUV.s, maxUV.t );
	compShader.Set( "HasMask", useMask ? 1 : 0 );
	compShader.Set( "Mode", (int)std::lround( output ) );
	compShader.Set( "Status", (int)st );
	compShader.Set( "Threshold", threshold );
	compShader.Set( "Softness", softness );
	compShader.Set( "Crop", cropL, cropR, cropT, cropB );
	compShader.Set( "Feather", std::max( feather, 0.0005f ) );
	compShader.Set( "Invert", invert > 0.5f ? 1 : 0 );
	compShader.Set( "Aspect", input.Height > 0 ? (float)input.Width / input.Height : 1.0f, 1.0f );
	quad.Draw();

	return FF_SUCCESS;
}

FFResult IMAGPersonKey::SetFloatParameter( unsigned int index, float value )
{
	switch( index )
	{
	case PID_OUTPUT: output = value; break;
	case PID_MODEL:
		model = value;
		engine.SetModel( (ipk::ModelChoice)std::min( 1, std::max( 0, (int)std::lround( value ) ) ) );
		break;
	case PID_RESOLUTION: resolution = value; break;
	case PID_THRESHOLD: threshold = value; break;
	case PID_SOFTNESS: softness = value; break;
	case PID_GROW: grow = value; PushParamsToEngine(); break;
	case PID_STABILITY: stability = value; PushParamsToEngine(); break;
	case PID_PEOPLE: people = value; PushParamsToEngine(); break;
	case PID_MINSIZE: minSize = value; PushParamsToEngine(); break;
	case PID_CROP_L: cropL = value; break;
	case PID_CROP_R: cropR = value; break;
	case PID_CROP_T: cropT = value; break;
	case PID_CROP_B: cropB = value; break;
	case PID_FEATHER: feather = value; break;
	case PID_INVERT: invert = value; break;
	case PID_LOWLATENCY: lowLatency = value; break;
	case PID_RESET:
		if( value > 0.5f )
			engine.RequestReset();
		break;
	default:
		return FF_FAIL;
	}
	return FF_SUCCESS;
}

float IMAGPersonKey::GetFloatParameter( unsigned int index )
{
	switch( index )
	{
	case PID_OUTPUT: return output;
	case PID_MODEL: return model;
	case PID_RESOLUTION: return resolution;
	case PID_THRESHOLD: return threshold;
	case PID_SOFTNESS: return softness;
	case PID_GROW: return grow;
	case PID_STABILITY: return stability;
	case PID_PEOPLE: return people;
	case PID_MINSIZE: return minSize;
	case PID_CROP_L: return cropL;
	case PID_CROP_R: return cropR;
	case PID_CROP_T: return cropT;
	case PID_CROP_B: return cropB;
	case PID_FEATHER: return feather;
	case PID_INVERT: return invert;
	case PID_LOWLATENCY: return lowLatency;
	case PID_RESET: return 0.0f;
	}
	return 0.0f;
}
