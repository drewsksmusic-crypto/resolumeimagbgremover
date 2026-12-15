// Minimal headless FFGL host for Linux (EGL + Mesa) used to exercise the real plugin binary:
// shaders, PBO readback, mask upload, compositing, and FFGL's context-state validation (debug builds).
// Usage: gl_host_test <plugin.so> <frames.rgba (top-down)> <w> <h> <count> <out_prefix> [output_mode] [people_mode]
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glew.h>
#include <dlfcn.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <ffgl/FFGL.h>

typedef FFMixed ( *PlugMain )( FFUInt32, FFMixed, FFInstanceID );

static void Check( const char* where )
{
	GLenum e = glGetError();
	if( e != GL_NO_ERROR )
	{
		std::printf( "GL error 0x%x at %s\n", e, where );
		std::exit( 1 );
	}
}

static FFMixed U( FFUInt32 v ) { FFMixed m; m.UIntValue = v; return m; }
static FFMixed P( void* p ) { FFMixed m; m.PointerValue = p; return m; }

static void SetParam( PlugMain pm, FFInstanceID inst, FFUInt32 id, float v )
{
	SetParameterStruct s;
	s.ParameterNumber = id;
	std::memcpy( &s.NewParameterValue.UIntValue, &v, 4 );
	pm( FF_SET_PARAMETER, P( &s ), inst );
}

int main( int argc, char** argv )
{
	if( argc < 7 )
		return 2;
	const char* soPath = argv[ 1 ];
	std::ifstream in( argv[ 2 ], std::ios::binary );
	int w = std::atoi( argv[ 3 ] ), h = std::atoi( argv[ 4 ] ), count = std::atoi( argv[ 5 ] );
	std::string outPrefix = argv[ 6 ];
	float outMode   = argc > 7 ? (float)std::atof( argv[ 7 ] ) : 0.0f;
	float peopleMode = argc > 8 ? (float)std::atof( argv[ 8 ] ) : 0.0f;
	float lowLatency = argc > 9 ? (float)std::atof( argv[ 9 ] ) : 0.0f;

	// --- EGL context, GL 4.1 core
	auto getPlatformDisplay = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress( "eglGetPlatformDisplayEXT" );
	EGLDisplay dpy = getPlatformDisplay ? getPlatformDisplay( EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr ) : eglGetDisplay( EGL_DEFAULT_DISPLAY );
	EGLint maj, min;
	if( !eglInitialize( dpy, &maj, &min ) ) { std::printf( "eglInitialize failed\n" ); return 1; }
	eglBindAPI( EGL_OPENGL_API );
	EGLint cfgAttr[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE };
	EGLConfig cfg; EGLint n = 0;
	eglChooseConfig( dpy, cfgAttr, &cfg, 1, &n );
	EGLint ctxAttr[] = { EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 1, EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE };
	EGLContext ctx = eglCreateContext( dpy, n ? cfg : nullptr, EGL_NO_CONTEXT, ctxAttr );
	if( ctx == EGL_NO_CONTEXT || !eglMakeCurrent( dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx ) ) { std::printf( "context failed\n" ); return 1; }
	glewExperimental = GL_TRUE;
	glewInit();
	glGetError();
	if( !glGenFramebuffers ) { std::printf( "glew failed\n" ); return 1; }
	std::printf( "GL: %s / %s\n", glGetString( GL_VERSION ), glGetString( GL_RENDERER ) );

	// --- host resources: input texture, output FBO (needs a VAO bound? no: plugin binds its own)
	GLuint inTex, outTex, outFbo;
	glGenTextures( 1, &inTex );
	glBindTexture( GL_TEXTURE_2D, inTex );
	glTexImage2D( GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr );
	glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR );
	glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR );
	glGenTextures( 1, &outTex );
	glBindTexture( GL_TEXTURE_2D, outTex );
	glTexImage2D( GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr );
	glBindTexture( GL_TEXTURE_2D, 0 );
	glGenFramebuffers( 1, &outFbo );
	glBindFramebuffer( GL_FRAMEBUFFER, outFbo );
	glFramebufferTexture2D( GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, outTex, 0 );
	glBindFramebuffer( GL_FRAMEBUFFER, 0 );
	Check( "host setup" );

	// --- load plugin
	void* lib = dlopen( soPath, RTLD_NOW );
	if( !lib ) { std::printf( "dlopen: %s\n", dlerror() ); return 1; }
	PlugMain pm = (PlugMain)dlsym( lib, "plugMain" );
	if( !pm ) { std::printf( "no plugMain\n" ); return 1; }
	if( pm( FF_INITIALISE_V2, U( 0 ), nullptr ).UIntValue != FF_SUCCESS ) { std::printf( "init failed\n" ); return 1; }
	FFUInt32 np = pm( FF_GET_NUM_PARAMETERS, U( 0 ), nullptr ).UIntValue;
	std::printf( "params: %u:", np );
	for( FFUInt32 i = 0; i < np; ++i )
		std::printf( " [%s]", (const char*)pm( FF_GET_PARAMETER_NAME, U( i ), nullptr ).PointerValue );
	std::printf( "\n" );

	FFGLViewportStruct vp = { 0, 0, (GLuint)w, (GLuint)h };
	FFInstanceID inst = pm( FF_INSTANTIATE_GL, P( &vp ), nullptr ).PointerValue;
	if( !inst || inst == (FFInstanceID)(uintptr_t)FF_FAIL ) { std::printf( "instantiate failed\n" ); return 1; }
	Check( "instantiate" );
	SetParam( pm, inst, 0, outMode );    // Output
	SetParam( pm, inst, 7, peopleMode ); // People
	SetParam( pm, inst, 8, 0.0f );       // Min size 0 (wide test shot, small people)
	SetParam( pm, inst, 15, lowLatency ); // Low Latency

	std::vector< uint8_t > frame( (size_t)w * h * 4 ), flipped( frame.size() ), out( frame.size() );
	FFGLTextureStruct texInfo = { (FFUInt32)w, (FFUInt32)h, (FFUInt32)w, (FFUInt32)h, inTex };
	FFGLTextureStruct* texPtr = &texInfo;
	ProcessOpenGLStruct pgl;
	pgl.numInputTextures = 1;
	pgl.inputTextures    = &texPtr;
	pgl.HostFBO          = outFbo;

	for( int i = 0; i < count; ++i )
	{
		in.read( (char*)frame.data(), frame.size() );
		if( !in ) break;
		for( int y = 0; y < h; ++y ) // top-down file -> GL bottom-up texture
			std::memcpy( &flipped[ (size_t)y * w * 4 ], &frame[ (size_t)( h - 1 - y ) * w * 4 ], (size_t)w * 4 );
		glBindTexture( GL_TEXTURE_2D, inTex );
		glTexSubImage2D( GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, flipped.data() );
		glBindTexture( GL_TEXTURE_2D, 0 );

		glBindFramebuffer( GL_FRAMEBUFFER, outFbo );
		glViewport( 0, 0, w, h );
		glClearColor( 0, 0, 0, 0 );
		glClear( GL_COLOR_BUFFER_BIT );
		FFUInt32 r = pm( FF_PROCESS_OPENGL, P( &pgl ), inst ).UIntValue;
		Check( "process" );
		if( r != FF_SUCCESS ) { std::printf( "process failed\n" ); return 1; }
		GLint bound = 0;
		glGetIntegerv( GL_FRAMEBUFFER_BINDING, &bound );
		if( bound != (GLint)outFbo ) { std::printf( "plugin left FBO %d bound\n", bound ); return 1; }
		GLint viewport[ 4 ];
		glGetIntegerv( GL_VIEWPORT, viewport );
		if( viewport[ 2 ] != w || viewport[ 3 ] != h ) { std::printf( "viewport not restored\n" ); return 1; }

		glReadPixels( 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, out.data() );
		glBindFramebuffer( GL_FRAMEBUFFER, 0 );
		std::this_thread::sleep_for( std::chrono::milliseconds( 300 ) ); // CPU inference is slow

		if( i == count - 1 || i % 5 == 0 )
		{
			char name[ 512 ];
			std::snprintf( name, sizeof( name ), "%s_%03d.rgba", outPrefix.c_str(), i );
			std::ofstream o( name, std::ios::binary );
			for( int y = h - 1; y >= 0; --y )
				o.write( (const char*)&out[ (size_t)y * w * 4 ], (size_t)w * 4 );
		}
	}
	pm( FF_DEINSTANTIATE_GL, U( 0 ), inst );
	pm( FF_DEINITIALISE, U( 0 ), nullptr );
	Check( "teardown" );
	std::printf( "host test ok\n" );
	return 0;
}
