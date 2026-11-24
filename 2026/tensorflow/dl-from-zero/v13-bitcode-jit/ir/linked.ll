; ModuleID = '<string>'
source_filename = "<string>"
target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx26.0.0"

; Function Attrs: mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite)
declare noalias noundef ptr @malloc(i64 noundef) local_unnamed_addr #0

; Function Attrs: mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite)
declare void @free(ptr allocptr nocapture noundef) local_unnamed_addr #1

; Function Attrs: nounwind
define void @program(ptr nocapture readonly %scores, ptr nocapture readonly %p, ptr nocapture readonly %ids, ptr nocapture writeonly %out, i32 %r, i32 %c, float %t) local_unnamed_addr #2 {
  %width = zext i32 %c to i64
  %height = zext i32 %r to i64
  %colbytes = shl nuw nsw i64 %width, 2
  %bytes = mul i64 %colbytes, %height
  %logp = tail call ptr @malloc(i64 %colbytes)
  %a = tail call ptr @malloc(i64 %bytes)
  %b = tail call ptr @malloc(i64 %bytes)
  %1 = icmp sgt i32 %c, 0
  br i1 %1, label %.lr.ph.i.preheader, label %correction.exit

.lr.ph.i.preheader:                               ; preds = %0
  %min.iters.check = icmp ult i32 %c, 4
  br i1 %min.iters.check, label %.lr.ph.i.preheader81, label %vector.ph

vector.ph:                                        ; preds = %.lr.ph.i.preheader
  %n.vec = and i64 %width, 2147483644
  br label %vector.body

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %2 = getelementptr inbounds nuw float, ptr %p, i64 %index
  %wide.load = load <4 x float>, ptr %2, align 4, !tbaa !6
  %3 = fcmp uge <4 x float> %wide.load, splat (float 0x3EB0C6F7A0000000)
  %.inv = fcmp ogt <4 x float> %wide.load, splat (float 1.000000e+00)
  %predphi = select <4 x i1> %.inv, <4 x float> splat (float 1.000000e+00), <4 x float> %wide.load
  %4 = tail call <4 x float> @llvm.log.v4f32(<4 x float> %predphi)
  %5 = select <4 x i1> %3, <4 x float> %4, <4 x float> splat (float 0xC02BA18AA0000000)
  %6 = getelementptr inbounds nuw float, ptr %logp, i64 %index
  store <4 x float> %5, ptr %6, align 4, !tbaa !6
  %index.next = add nuw i64 %index, 4
  %7 = icmp eq i64 %index.next, %n.vec
  br i1 %7, label %middle.block, label %vector.body, !llvm.loop !10

middle.block:                                     ; preds = %vector.body
  %cmp.n = icmp eq i64 %n.vec, %width
  br i1 %cmp.n, label %correction.exit, label %.lr.ph.i.preheader81

.lr.ph.i.preheader81:                             ; preds = %.lr.ph.i.preheader, %middle.block
  %indvars.iv.i.ph = phi i64 [ 0, %.lr.ph.i.preheader ], [ %n.vec, %middle.block ]
  br label %.lr.ph.i

.lr.ph.i:                                         ; preds = %.lr.ph.i.preheader81, %.cont.i
  %indvars.iv.i = phi i64 [ %indvars.iv.next.i, %.cont.i ], [ %indvars.iv.i.ph, %.lr.ph.i.preheader81 ]
  %8 = getelementptr inbounds nuw float, ptr %p, i64 %indvars.iv.i
  %9 = load float, ptr %8, align 4, !tbaa !6
  %10 = fcmp olt float %9, 0x3EB0C6F7A0000000
  br i1 %10, label %.cont.i, label %.else.i

.else.i:                                          ; preds = %.lr.ph.i
  %11 = fcmp ogt float %9, 1.000000e+00
  br i1 %11, label %.cont.i, label %.else.else.i

.else.else.i:                                     ; preds = %.else.i
  br label %.cont.i

.cont.i:                                          ; preds = %.else.else.i, %.else.i, %.lr.ph.i
  %12 = phi float [ 0x3EB0C6F7A0000000, %.lr.ph.i ], [ 1.000000e+00, %.else.i ], [ %9, %.else.else.i ]
  %13 = tail call float @llvm.log.f32(float %12)
  %14 = getelementptr inbounds nuw float, ptr %logp, i64 %indvars.iv.i
  store float %13, ptr %14, align 4, !tbaa !6
  %indvars.iv.next.i = add nuw nsw i64 %indvars.iv.i, 1
  %exitcond.not.i = icmp eq i64 %indvars.iv.next.i, %width
  br i1 %exitcond.not.i, label %correction.exit, label %.lr.ph.i, !llvm.loop !14

correction.exit:                                  ; preds = %.cont.i, %middle.block, %0
  %15 = mul nsw i32 %c, %r
  %16 = icmp sgt i32 %15, 0
  br i1 %16, label %iter.check, label %temperature_scale.exit

iter.check:                                       ; preds = %correction.exit
  %wide.trip.count.i2 = zext nneg i32 %15 to i64
  %min.iters.check20 = icmp ult i32 %15, 4
  br i1 %min.iters.check20, label %.lr.ph.i3.preheader, label %vector.main.loop.iter.check

vector.main.loop.iter.check:                      ; preds = %iter.check
  %min.iters.check22 = icmp ult i32 %15, 16
  br i1 %min.iters.check22, label %vec.epilog.ph, label %vector.ph23

vector.ph23:                                      ; preds = %vector.main.loop.iter.check
  %n.vec25 = and i64 %wide.trip.count.i2, 2147483632
  %broadcast.splatinsert = insertelement <4 x float> poison, float %t, i64 0
  %broadcast.splat = shufflevector <4 x float> %broadcast.splatinsert, <4 x float> poison, <4 x i32> zeroinitializer
  br label %vector.body26

vector.body26:                                    ; preds = %vector.body26, %vector.ph23
  %index27 = phi i64 [ 0, %vector.ph23 ], [ %index.next32, %vector.body26 ]
  %17 = getelementptr inbounds nuw float, ptr %scores, i64 %index27
  %18 = getelementptr inbounds nuw i8, ptr %17, i64 16
  %19 = getelementptr inbounds nuw i8, ptr %17, i64 32
  %20 = getelementptr inbounds nuw i8, ptr %17, i64 48
  %wide.load28 = load <4 x float>, ptr %17, align 4, !tbaa !6
  %wide.load29 = load <4 x float>, ptr %18, align 4, !tbaa !6
  %wide.load30 = load <4 x float>, ptr %19, align 4, !tbaa !6
  %wide.load31 = load <4 x float>, ptr %20, align 4, !tbaa !6
  %21 = fdiv <4 x float> %wide.load28, %broadcast.splat
  %22 = fdiv <4 x float> %wide.load29, %broadcast.splat
  %23 = fdiv <4 x float> %wide.load30, %broadcast.splat
  %24 = fdiv <4 x float> %wide.load31, %broadcast.splat
  %25 = getelementptr inbounds nuw float, ptr %a, i64 %index27
  %26 = getelementptr inbounds nuw i8, ptr %25, i64 16
  %27 = getelementptr inbounds nuw i8, ptr %25, i64 32
  %28 = getelementptr inbounds nuw i8, ptr %25, i64 48
  store <4 x float> %21, ptr %25, align 4, !tbaa !6
  store <4 x float> %22, ptr %26, align 4, !tbaa !6
  store <4 x float> %23, ptr %27, align 4, !tbaa !6
  store <4 x float> %24, ptr %28, align 4, !tbaa !6
  %index.next32 = add nuw i64 %index27, 16
  %29 = icmp eq i64 %index.next32, %n.vec25
  br i1 %29, label %middle.block18, label %vector.body26, !llvm.loop !15

middle.block18:                                   ; preds = %vector.body26
  %cmp.n33 = icmp eq i64 %n.vec25, %wide.trip.count.i2
  br i1 %cmp.n33, label %temperature_scale.exit, label %vec.epilog.iter.check

vec.epilog.iter.check:                            ; preds = %middle.block18
  %n.vec.remaining = and i64 %wide.trip.count.i2, 12
  %min.epilog.iters.check = icmp eq i64 %n.vec.remaining, 0
  br i1 %min.epilog.iters.check, label %.lr.ph.i3.preheader, label %vec.epilog.ph

vec.epilog.ph:                                    ; preds = %vec.epilog.iter.check, %vector.main.loop.iter.check
  %vec.epilog.resume.val = phi i64 [ %n.vec25, %vec.epilog.iter.check ], [ 0, %vector.main.loop.iter.check ]
  %n.vec35 = and i64 %wide.trip.count.i2, 2147483644
  %broadcast.splatinsert38 = insertelement <4 x float> poison, float %t, i64 0
  %broadcast.splat39 = shufflevector <4 x float> %broadcast.splatinsert38, <4 x float> poison, <4 x i32> zeroinitializer
  br label %vec.epilog.vector.body

vec.epilog.vector.body:                           ; preds = %vec.epilog.vector.body, %vec.epilog.ph
  %index36 = phi i64 [ %vec.epilog.resume.val, %vec.epilog.ph ], [ %index.next40, %vec.epilog.vector.body ]
  %30 = getelementptr inbounds nuw float, ptr %scores, i64 %index36
  %wide.load37 = load <4 x float>, ptr %30, align 4, !tbaa !6
  %31 = fdiv <4 x float> %wide.load37, %broadcast.splat39
  %32 = getelementptr inbounds nuw float, ptr %a, i64 %index36
  store <4 x float> %31, ptr %32, align 4, !tbaa !6
  %index.next40 = add nuw i64 %index36, 4
  %33 = icmp eq i64 %index.next40, %n.vec35
  br i1 %33, label %vec.epilog.middle.block, label %vec.epilog.vector.body, !llvm.loop !16

vec.epilog.middle.block:                          ; preds = %vec.epilog.vector.body
  %cmp.n41 = icmp eq i64 %n.vec35, %wide.trip.count.i2
  br i1 %cmp.n41, label %temperature_scale.exit, label %.lr.ph.i3.preheader

.lr.ph.i3.preheader:                              ; preds = %vec.epilog.iter.check, %vec.epilog.middle.block, %iter.check
  %indvars.iv.i4.ph = phi i64 [ %n.vec25, %vec.epilog.iter.check ], [ 0, %iter.check ], [ %n.vec35, %vec.epilog.middle.block ]
  br label %.lr.ph.i3

.lr.ph.i3:                                        ; preds = %.lr.ph.i3.preheader, %.lr.ph.i3
  %indvars.iv.i4 = phi i64 [ %indvars.iv.next.i5, %.lr.ph.i3 ], [ %indvars.iv.i4.ph, %.lr.ph.i3.preheader ]
  %34 = getelementptr inbounds nuw float, ptr %scores, i64 %indvars.iv.i4
  %35 = load float, ptr %34, align 4, !tbaa !6
  %36 = fdiv float %35, %t
  %37 = getelementptr inbounds nuw float, ptr %a, i64 %indvars.iv.i4
  store float %36, ptr %37, align 4, !tbaa !6
  %indvars.iv.next.i5 = add nuw nsw i64 %indvars.iv.i4, 1
  %exitcond.not.i6 = icmp eq i64 %indvars.iv.next.i5, %wide.trip.count.i2
  br i1 %exitcond.not.i6, label %temperature_scale.exit, label %.lr.ph.i3, !llvm.loop !17

temperature_scale.exit:                           ; preds = %.lr.ph.i3, %middle.block18, %vec.epilog.middle.block, %correction.exit
  %38 = icmp sgt i32 %r, 0
  %or.cond.i = and i1 %38, %1
  br i1 %or.cond.i, label %iter.check47.preheader, label %mask_duplicates.exit

iter.check47.preheader:                           ; preds = %temperature_scale.exit
  %min.iters.check45 = icmp ult i32 %c, 4
  %min.iters.check48 = icmp ult i32 %c, 16
  %n.vec52 = and i64 %width, 2147483632
  %cmp.n64 = icmp eq i64 %n.vec52, %width
  %n.vec.remaining70 = and i64 %width, 12
  %min.epilog.iters.check71 = icmp eq i64 %n.vec.remaining70, 0
  %n.vec73 = and i64 %width, 2147483644
  %cmp.n79 = icmp eq i64 %n.vec73, %width
  br label %iter.check47

iter.check47:                                     ; preds = %iter.check47.preheader, %._crit_edge.us.i
  %indvars.iv6.i = phi i64 [ %indvars.iv.next7.i, %._crit_edge.us.i ], [ 0, %iter.check47.preheader ]
  %39 = mul nuw nsw i64 %indvars.iv6.i, %width
  br i1 %min.iters.check45, label %vec.epilog.scalar.ph67.preheader, label %vector.main.loop.iter.check49

vector.main.loop.iter.check49:                    ; preds = %iter.check47
  br i1 %min.iters.check48, label %vec.epilog.ph68, label %vector.body53

vector.body53:                                    ; preds = %vector.main.loop.iter.check49, %vector.body53
  %index54 = phi i64 [ %index.next63, %vector.body53 ], [ 0, %vector.main.loop.iter.check49 ]
  %40 = add nuw nsw i64 %index54, %39
  %41 = getelementptr inbounds nuw float, ptr %a, i64 %40
  %42 = getelementptr inbounds nuw i8, ptr %41, i64 16
  %43 = getelementptr inbounds nuw i8, ptr %41, i64 32
  %44 = getelementptr inbounds nuw i8, ptr %41, i64 48
  %wide.load55 = load <4 x float>, ptr %41, align 4, !tbaa !6
  %wide.load56 = load <4 x float>, ptr %42, align 4, !tbaa !6
  %wide.load57 = load <4 x float>, ptr %43, align 4, !tbaa !6
  %wide.load58 = load <4 x float>, ptr %44, align 4, !tbaa !6
  %45 = getelementptr inbounds nuw float, ptr %logp, i64 %index54
  %46 = getelementptr inbounds nuw i8, ptr %45, i64 16
  %47 = getelementptr inbounds nuw i8, ptr %45, i64 32
  %48 = getelementptr inbounds nuw i8, ptr %45, i64 48
  %wide.load59 = load <4 x float>, ptr %45, align 4, !tbaa !6
  %wide.load60 = load <4 x float>, ptr %46, align 4, !tbaa !6
  %wide.load61 = load <4 x float>, ptr %47, align 4, !tbaa !6
  %wide.load62 = load <4 x float>, ptr %48, align 4, !tbaa !6
  %49 = fsub <4 x float> %wide.load55, %wide.load59
  %50 = fsub <4 x float> %wide.load56, %wide.load60
  %51 = fsub <4 x float> %wide.load57, %wide.load61
  %52 = fsub <4 x float> %wide.load58, %wide.load62
  %53 = getelementptr inbounds nuw float, ptr %b, i64 %40
  %54 = getelementptr inbounds nuw i8, ptr %53, i64 16
  %55 = getelementptr inbounds nuw i8, ptr %53, i64 32
  %56 = getelementptr inbounds nuw i8, ptr %53, i64 48
  store <4 x float> %49, ptr %53, align 4, !tbaa !6
  store <4 x float> %50, ptr %54, align 4, !tbaa !6
  store <4 x float> %51, ptr %55, align 4, !tbaa !6
  store <4 x float> %52, ptr %56, align 4, !tbaa !6
  %index.next63 = add nuw i64 %index54, 16
  %57 = icmp eq i64 %index.next63, %n.vec52
  br i1 %57, label %middle.block43, label %vector.body53, !llvm.loop !18

middle.block43:                                   ; preds = %vector.body53
  br i1 %cmp.n64, label %._crit_edge.us.i, label %vec.epilog.iter.check69

vec.epilog.iter.check69:                          ; preds = %middle.block43
  br i1 %min.epilog.iters.check71, label %vec.epilog.scalar.ph67.preheader, label %vec.epilog.ph68

vec.epilog.ph68:                                  ; preds = %vec.epilog.iter.check69, %vector.main.loop.iter.check49
  %vec.epilog.resume.val65 = phi i64 [ %n.vec52, %vec.epilog.iter.check69 ], [ 0, %vector.main.loop.iter.check49 ]
  br label %vec.epilog.vector.body74

vec.epilog.vector.body74:                         ; preds = %vec.epilog.vector.body74, %vec.epilog.ph68
  %index75 = phi i64 [ %vec.epilog.resume.val65, %vec.epilog.ph68 ], [ %index.next78, %vec.epilog.vector.body74 ]
  %58 = add nuw nsw i64 %index75, %39
  %59 = getelementptr inbounds nuw float, ptr %a, i64 %58
  %wide.load76 = load <4 x float>, ptr %59, align 4, !tbaa !6
  %60 = getelementptr inbounds nuw float, ptr %logp, i64 %index75
  %wide.load77 = load <4 x float>, ptr %60, align 4, !tbaa !6
  %61 = fsub <4 x float> %wide.load76, %wide.load77
  %62 = getelementptr inbounds nuw float, ptr %b, i64 %58
  store <4 x float> %61, ptr %62, align 4, !tbaa !6
  %index.next78 = add nuw i64 %index75, 4
  %63 = icmp eq i64 %index.next78, %n.vec73
  br i1 %63, label %vec.epilog.middle.block66, label %vec.epilog.vector.body74, !llvm.loop !19

vec.epilog.middle.block66:                        ; preds = %vec.epilog.vector.body74
  br i1 %cmp.n79, label %._crit_edge.us.i, label %vec.epilog.scalar.ph67.preheader

vec.epilog.scalar.ph67.preheader:                 ; preds = %vec.epilog.iter.check69, %vec.epilog.middle.block66, %iter.check47
  %indvars.iv.i7.ph = phi i64 [ %n.vec52, %vec.epilog.iter.check69 ], [ 0, %iter.check47 ], [ %n.vec73, %vec.epilog.middle.block66 ]
  br label %vec.epilog.scalar.ph67

vec.epilog.scalar.ph67:                           ; preds = %vec.epilog.scalar.ph67.preheader, %vec.epilog.scalar.ph67
  %indvars.iv.i7 = phi i64 [ %indvars.iv.next.i8, %vec.epilog.scalar.ph67 ], [ %indvars.iv.i7.ph, %vec.epilog.scalar.ph67.preheader ]
  %64 = add nuw nsw i64 %indvars.iv.i7, %39
  %65 = getelementptr inbounds nuw float, ptr %a, i64 %64
  %66 = load float, ptr %65, align 4, !tbaa !6
  %67 = getelementptr inbounds nuw float, ptr %logp, i64 %indvars.iv.i7
  %68 = load float, ptr %67, align 4, !tbaa !6
  %69 = fsub float %66, %68
  %70 = getelementptr inbounds nuw float, ptr %b, i64 %64
  store float %69, ptr %70, align 4, !tbaa !6
  %indvars.iv.next.i8 = add nuw nsw i64 %indvars.iv.i7, 1
  %exitcond.not.i9 = icmp eq i64 %indvars.iv.next.i8, %width
  br i1 %exitcond.not.i9, label %._crit_edge.us.i, label %vec.epilog.scalar.ph67, !llvm.loop !20

._crit_edge.us.i:                                 ; preds = %vec.epilog.scalar.ph67, %vec.epilog.middle.block66, %middle.block43
  %indvars.iv.next7.i = add nuw nsw i64 %indvars.iv6.i, 1
  %exitcond10.not.i = icmp eq i64 %indvars.iv.next7.i, %height
  br i1 %exitcond10.not.i, label %.preheader.us.i12, label %iter.check47, !llvm.loop !21

.preheader.us.i12:                                ; preds = %._crit_edge.us.i, %._crit_edge.us.i16
  %indvars.iv9.i = phi i64 [ %indvars.iv.next10.i, %._crit_edge.us.i16 ], [ 0, %._crit_edge.us.i ]
  %71 = getelementptr inbounds nuw i32, ptr %ids, i64 %indvars.iv9.i
  %72 = mul nuw nsw i64 %indvars.iv9.i, %width
  br label %73

73:                                               ; preds = %.thread.us.i, %.preheader.us.i12
  %indvars.iv.i13 = phi i64 [ 0, %.preheader.us.i12 ], [ %indvars.iv.next.i14, %.thread.us.i ]
  %.not.us.i = icmp eq i64 %indvars.iv.i13, %indvars.iv9.i
  br i1 %.not.us.i, label %.thread.us.i, label %74

74:                                               ; preds = %73
  %75 = getelementptr inbounds nuw i32, ptr %ids, i64 %indvars.iv.i13
  %76 = load i32, ptr %75, align 4, !tbaa !22
  %77 = load i32, ptr %71, align 4, !tbaa !22
  %78 = icmp eq i32 %76, %77
  %cond.fr.us.i = freeze i1 %78
  %spec.select.us.i = select i1 %cond.fr.us.i, float 0xC7847AE140000000, float 0.000000e+00
  br label %.thread.us.i

.thread.us.i:                                     ; preds = %74, %73
  %79 = phi float [ %spec.select.us.i, %74 ], [ 0.000000e+00, %73 ]
  %80 = add nuw nsw i64 %indvars.iv.i13, %72
  %.in.us.i = getelementptr inbounds nuw float, ptr %b, i64 %80
  %81 = load float, ptr %.in.us.i, align 4, !tbaa !6
  %82 = fadd float %79, %81
  %83 = getelementptr inbounds nuw float, ptr %out, i64 %80
  store float %82, ptr %83, align 4, !tbaa !6
  %indvars.iv.next.i14 = add nuw nsw i64 %indvars.iv.i13, 1
  %exitcond.not.i15 = icmp eq i64 %indvars.iv.next.i14, %width
  br i1 %exitcond.not.i15, label %._crit_edge.us.i16, label %73, !llvm.loop !24

._crit_edge.us.i16:                               ; preds = %.thread.us.i
  %indvars.iv.next10.i = add nuw nsw i64 %indvars.iv9.i, 1
  %exitcond14.not.i = icmp eq i64 %indvars.iv.next10.i, %height
  br i1 %exitcond14.not.i, label %mask_duplicates.exit, label %.preheader.us.i12, !llvm.loop !25

mask_duplicates.exit:                             ; preds = %._crit_edge.us.i16, %temperature_scale.exit
  tail call void @free(ptr %b)
  tail call void @free(ptr %a)
  tail call void @free(ptr %logp)
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.log.f32(float) #3

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare <4 x float> @llvm.log.v4f32(<4 x float>) #4

attributes #0 = { mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite) "alloc-family"="malloc" }
attributes #1 = { mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite) "alloc-family"="malloc" }
attributes #2 = { nounwind "target-cpu"="apple-m1" "target-features"="+aes,+altnzcv,+bti,+ccdp,+ccidx,+complxnum,+crc,+dit,+dotprod,+flagm,+fp-armv8,+fp16fml,+fptoint,+fullfp16,+jsconv,+lse,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+specrestrict,+ssbs,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8.5a,+v8a,+zcm,+zcz" }
attributes #3 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.ident = !{!0}
!llvm.module.flags = !{!1, !2, !3, !4, !5}

!0 = !{!"Apple clang version 17.0.0 (clang-1700.3.19.1)"}
!1 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 0]}
!2 = !{i32 1, !"wchar_size", i32 4}
!3 = !{i32 8, !"PIC Level", i32 2}
!4 = !{i32 7, !"uwtable", i32 1}
!5 = !{i32 7, !"frame-pointer", i32 1}
!6 = !{!7, !7, i64 0}
!7 = !{!"float", !8, i64 0}
!8 = !{!"omnipotent char", !9, i64 0}
!9 = !{!"Simple C++ TBAA"}
!10 = distinct !{!10, !11, !12, !13}
!11 = !{!"llvm.loop.mustprogress"}
!12 = !{!"llvm.loop.isvectorized", i32 1}
!13 = !{!"llvm.loop.unroll.runtime.disable"}
!14 = distinct !{!14, !11, !13, !12}
!15 = distinct !{!15, !11, !12, !13}
!16 = distinct !{!16, !11, !12, !13}
!17 = distinct !{!17, !11, !13, !12}
!18 = distinct !{!18, !11, !12, !13}
!19 = distinct !{!19, !11, !12, !13}
!20 = distinct !{!20, !11, !13, !12}
!21 = distinct !{!21, !11}
!22 = !{!23, !23, i64 0}
!23 = !{!"int", !8, i64 0}
!24 = distinct !{!24, !11}
!25 = distinct !{!25, !11}
