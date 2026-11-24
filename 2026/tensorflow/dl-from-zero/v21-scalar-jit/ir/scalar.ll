source_filename = "loop.cpp"
target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx26.0.0"

; Function Attrs: mustprogress nounwind ssp uwtable(sync)
define void @program(ptr nocapture noundef readonly %0, ptr nocapture noundef readonly %1, ptr nocapture noundef readonly %2, ptr nocapture noundef writeonly %3, i32 noundef %4, i32 noundef %5, float noundef %6) local_unnamed_addr #0 {
  %8 = ptrtoint ptr %0 to i64
  %9 = ptrtoint ptr %3 to i64
  %10 = sext i32 %5 to i64
  %11 = shl nsw i64 %10, 2
  %12 = tail call ptr @malloc(i64 noundef %11) #5
  %13 = icmp sgt i32 %5, 0
  br i1 %13, label %.lr.ph.preheader, label %._crit_edge42

.lr.ph.preheader:                                 ; preds = %7
  %wide.trip.count = zext nneg i32 %5 to i64
  %min.iters.check = icmp ult i32 %5, 4
  br i1 %min.iters.check, label %.lr.ph.preheader102, label %vector.ph

vector.ph:                                        ; preds = %.lr.ph.preheader
  %n.vec = and i64 %wide.trip.count, 2147483644
  br label %vector.body

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %14 = getelementptr inbounds nuw float, ptr %1, i64 %index
  %wide.load = load <4 x float>, ptr %14, align 4, !tbaa !6
  %15 = fcmp olt <4 x float> %wide.load, splat (float 0x3EB0C6F7A0000000)
  %16 = fcmp ogt <4 x float> %wide.load, splat (float 1.000000e+00)
  %17 = select <4 x i1> %16, <4 x float> splat (float 1.000000e+00), <4 x float> %wide.load
  %18 = tail call <4 x float> @llvm.log.v4f32(<4 x float> %17)
  %19 = select <4 x i1> %15, <4 x float> splat (float 0xC02BA18AA0000000), <4 x float> %18
  %20 = getelementptr inbounds nuw float, ptr %12, i64 %index
  store <4 x float> %19, ptr %20, align 4, !tbaa !6
  %index.next = add nuw i64 %index, 4
  %21 = icmp eq i64 %index.next, %n.vec
  br i1 %21, label %middle.block, label %vector.body, !llvm.loop !10

middle.block:                                     ; preds = %vector.body
  %cmp.n = icmp eq i64 %n.vec, %wide.trip.count
  br i1 %cmp.n, label %.preheader37, label %.lr.ph.preheader102

.lr.ph.preheader102:                              ; preds = %.lr.ph.preheader, %middle.block
  %indvars.iv.ph = phi i64 [ 0, %.lr.ph.preheader ], [ %n.vec, %middle.block ]
  br label %.lr.ph

.preheader37:                                     ; preds = %.lr.ph, %middle.block
  %22 = icmp slt i32 %4, 1
  br i1 %22, label %._crit_edge42, label %.preheader.us.preheader

.preheader.us.preheader:                          ; preds = %.preheader37
  %23 = zext nneg i32 %5 to i64
  %wide.trip.count53 = zext nneg i32 %4 to i64
  %24 = sub i64 %9, %8
  %min.iters.check58 = icmp ult i32 %5, 4
  %diff.check = icmp ult i64 %24, 64
  %or.cond = or i1 %min.iters.check58, %diff.check
  %min.iters.check60 = icmp ult i32 %5, 16
  %n.vec63 = and i64 %wide.trip.count, 2147483632
  %broadcast.splatinsert = insertelement <4 x float> poison, float %6, i64 0
  %broadcast.splat = shufflevector <4 x float> %broadcast.splatinsert, <4 x float> poison, <4 x i32> zeroinitializer
  %cmp.n83 = icmp eq i64 %n.vec63, %wide.trip.count
  %n.vec.remaining = and i64 %wide.trip.count, 12
  %min.epilog.iters.check = icmp eq i64 %n.vec.remaining, 0
  %n.vec86 = and i64 %wide.trip.count, 2147483644
  %broadcast.splatinsert91 = insertelement <4 x float> poison, float %6, i64 0
  %broadcast.splat92 = shufflevector <4 x float> %broadcast.splatinsert91, <4 x float> poison, <4 x i32> zeroinitializer
  %cmp.n100 = icmp eq i64 %n.vec86, %wide.trip.count
  br label %iter.check

iter.check:                                       ; preds = %.preheader.us.preheader, %._crit_edge.us
  %indvars.iv50 = phi i64 [ 0, %.preheader.us.preheader ], [ %indvars.iv.next51, %._crit_edge.us ]
  %25 = mul nuw nsw i64 %indvars.iv50, %23
  %26 = getelementptr inbounds nuw i32, ptr %2, i64 %indvars.iv50
  %27 = load i32, ptr %26, align 4, !tbaa !14
  br i1 %or.cond, label %vec.epilog.scalar.ph.preheader, label %vector.main.loop.iter.check

vector.main.loop.iter.check:                      ; preds = %iter.check
  br i1 %min.iters.check60, label %vec.epilog.ph, label %vector.ph61

vector.ph61:                                      ; preds = %vector.main.loop.iter.check
  %broadcast.splatinsert78 = insertelement <4 x i64> poison, i64 %indvars.iv50, i64 0
  %broadcast.splat79 = shufflevector <4 x i64> %broadcast.splatinsert78, <4 x i64> poison, <4 x i32> zeroinitializer
  %broadcast.splatinsert80 = insertelement <4 x i32> poison, i32 %27, i64 0
  %broadcast.splat81 = shufflevector <4 x i32> %broadcast.splatinsert80, <4 x i32> poison, <4 x i32> zeroinitializer
  br label %vector.body64

vector.body64:                                    ; preds = %vector.body64, %vector.ph61
  %index65 = phi i64 [ 0, %vector.ph61 ], [ %index.next82, %vector.body64 ]
  %vec.ind = phi <4 x i64> [ <i64 0, i64 1, i64 2, i64 3>, %vector.ph61 ], [ %vec.ind.next, %vector.body64 ]
  %step.add = add <4 x i64> %vec.ind, splat (i64 4)
  %step.add.2 = add <4 x i64> %vec.ind, splat (i64 8)
  %step.add.3 = add <4 x i64> %vec.ind, splat (i64 12)
  %28 = add nuw nsw i64 %index65, %25
  %29 = getelementptr inbounds nuw float, ptr %0, i64 %28
  %30 = getelementptr inbounds nuw i8, ptr %29, i64 16
  %31 = getelementptr inbounds nuw i8, ptr %29, i64 32
  %32 = getelementptr inbounds nuw i8, ptr %29, i64 48
  %wide.load66 = load <4 x float>, ptr %29, align 4, !tbaa !6
  %wide.load67 = load <4 x float>, ptr %30, align 4, !tbaa !6
  %wide.load68 = load <4 x float>, ptr %31, align 4, !tbaa !6
  %wide.load69 = load <4 x float>, ptr %32, align 4, !tbaa !6
  %33 = fdiv <4 x float> %wide.load66, %broadcast.splat
  %34 = fdiv <4 x float> %wide.load67, %broadcast.splat
  %35 = fdiv <4 x float> %wide.load68, %broadcast.splat
  %36 = fdiv <4 x float> %wide.load69, %broadcast.splat
  %37 = getelementptr inbounds nuw float, ptr %12, i64 %index65
  %38 = getelementptr inbounds nuw i8, ptr %37, i64 16
  %39 = getelementptr inbounds nuw i8, ptr %37, i64 32
  %40 = getelementptr inbounds nuw i8, ptr %37, i64 48
  %wide.load70 = load <4 x float>, ptr %37, align 4, !tbaa !6
  %wide.load71 = load <4 x float>, ptr %38, align 4, !tbaa !6
  %wide.load72 = load <4 x float>, ptr %39, align 4, !tbaa !6
  %wide.load73 = load <4 x float>, ptr %40, align 4, !tbaa !6
  %41 = fsub <4 x float> %33, %wide.load70
  %42 = fsub <4 x float> %34, %wide.load71
  %43 = fsub <4 x float> %35, %wide.load72
  %44 = fsub <4 x float> %36, %wide.load73
  %45 = getelementptr inbounds nuw i32, ptr %2, i64 %index65
  %46 = getelementptr inbounds nuw i8, ptr %45, i64 16
  %47 = getelementptr inbounds nuw i8, ptr %45, i64 32
  %48 = getelementptr inbounds nuw i8, ptr %45, i64 48
  %wide.load74 = load <4 x i32>, ptr %45, align 4, !tbaa !14
  %wide.load75 = load <4 x i32>, ptr %46, align 4, !tbaa !14
  %wide.load76 = load <4 x i32>, ptr %47, align 4, !tbaa !14
  %wide.load77 = load <4 x i32>, ptr %48, align 4, !tbaa !14
  %49 = icmp ne <4 x i64> %broadcast.splat79, %vec.ind
  %50 = icmp ne <4 x i64> %broadcast.splat79, %step.add
  %51 = icmp ne <4 x i64> %broadcast.splat79, %step.add.2
  %52 = icmp ne <4 x i64> %broadcast.splat79, %step.add.3
  %53 = icmp eq <4 x i32> %broadcast.splat81, %wide.load74
  %54 = icmp eq <4 x i32> %broadcast.splat81, %wide.load75
  %55 = icmp eq <4 x i32> %broadcast.splat81, %wide.load76
  %56 = icmp eq <4 x i32> %broadcast.splat81, %wide.load77
  %57 = and <4 x i1> %49, %53
  %58 = and <4 x i1> %50, %54
  %59 = and <4 x i1> %51, %55
  %60 = and <4 x i1> %52, %56
  %61 = select <4 x i1> %57, <4 x float> splat (float 0xC7847AE140000000), <4 x float> zeroinitializer
  %62 = select <4 x i1> %58, <4 x float> splat (float 0xC7847AE140000000), <4 x float> zeroinitializer
  %63 = select <4 x i1> %59, <4 x float> splat (float 0xC7847AE140000000), <4 x float> zeroinitializer
  %64 = select <4 x i1> %60, <4 x float> splat (float 0xC7847AE140000000), <4 x float> zeroinitializer
  %65 = fadd <4 x float> %41, %61
  %66 = fadd <4 x float> %42, %62
  %67 = fadd <4 x float> %43, %63
  %68 = fadd <4 x float> %44, %64
  %69 = getelementptr inbounds nuw float, ptr %3, i64 %28
  %70 = getelementptr inbounds nuw i8, ptr %69, i64 16
  %71 = getelementptr inbounds nuw i8, ptr %69, i64 32
  %72 = getelementptr inbounds nuw i8, ptr %69, i64 48
  store <4 x float> %65, ptr %69, align 4, !tbaa !6
  store <4 x float> %66, ptr %70, align 4, !tbaa !6
  store <4 x float> %67, ptr %71, align 4, !tbaa !6
  store <4 x float> %68, ptr %72, align 4, !tbaa !6
  %index.next82 = add nuw i64 %index65, 16
  %vec.ind.next = add <4 x i64> %vec.ind, splat (i64 16)
  %73 = icmp eq i64 %index.next82, %n.vec63
  br i1 %73, label %middle.block56, label %vector.body64, !llvm.loop !16

middle.block56:                                   ; preds = %vector.body64
  br i1 %cmp.n83, label %._crit_edge.us, label %vec.epilog.iter.check

vec.epilog.iter.check:                            ; preds = %middle.block56
  br i1 %min.epilog.iters.check, label %vec.epilog.scalar.ph.preheader, label %vec.epilog.ph

vec.epilog.ph:                                    ; preds = %vec.epilog.iter.check, %vector.main.loop.iter.check
  %bc.resume.val84 = phi i64 [ %n.vec63, %vec.epilog.iter.check ], [ 0, %vector.main.loop.iter.check ]
  %.splatinsert = insertelement <4 x i64> poison, i64 %bc.resume.val84, i64 0
  %.splat = shufflevector <4 x i64> %.splatinsert, <4 x i64> poison, <4 x i32> zeroinitializer
  %induction = or disjoint <4 x i64> %.splat, <i64 0, i64 1, i64 2, i64 3>
  %broadcast.splatinsert95 = insertelement <4 x i64> poison, i64 %indvars.iv50, i64 0
  %broadcast.splat96 = shufflevector <4 x i64> %broadcast.splatinsert95, <4 x i64> poison, <4 x i32> zeroinitializer
  %broadcast.splatinsert97 = insertelement <4 x i32> poison, i32 %27, i64 0
  %broadcast.splat98 = shufflevector <4 x i32> %broadcast.splatinsert97, <4 x i32> poison, <4 x i32> zeroinitializer
  br label %vec.epilog.vector.body

vec.epilog.vector.body:                           ; preds = %vec.epilog.vector.body, %vec.epilog.ph
  %index87 = phi i64 [ %bc.resume.val84, %vec.epilog.ph ], [ %index.next99, %vec.epilog.vector.body ]
  %vec.ind88 = phi <4 x i64> [ %induction, %vec.epilog.ph ], [ %vec.ind.next89, %vec.epilog.vector.body ]
  %74 = add nuw nsw i64 %index87, %25
  %75 = getelementptr inbounds nuw float, ptr %0, i64 %74
  %wide.load90 = load <4 x float>, ptr %75, align 4, !tbaa !6
  %76 = fdiv <4 x float> %wide.load90, %broadcast.splat92
  %77 = getelementptr inbounds nuw float, ptr %12, i64 %index87
  %wide.load93 = load <4 x float>, ptr %77, align 4, !tbaa !6
  %78 = fsub <4 x float> %76, %wide.load93
  %79 = getelementptr inbounds nuw i32, ptr %2, i64 %index87
  %wide.load94 = load <4 x i32>, ptr %79, align 4, !tbaa !14
  %80 = icmp ne <4 x i64> %broadcast.splat96, %vec.ind88
  %81 = icmp eq <4 x i32> %broadcast.splat98, %wide.load94
  %82 = and <4 x i1> %80, %81
  %83 = select <4 x i1> %82, <4 x float> splat (float 0xC7847AE140000000), <4 x float> zeroinitializer
  %84 = fadd <4 x float> %78, %83
  %85 = getelementptr inbounds nuw float, ptr %3, i64 %74
  store <4 x float> %84, ptr %85, align 4, !tbaa !6
  %index.next99 = add nuw i64 %index87, 4
  %vec.ind.next89 = add <4 x i64> %vec.ind88, splat (i64 4)
  %86 = icmp eq i64 %index.next99, %n.vec86
  br i1 %86, label %vec.epilog.middle.block, label %vec.epilog.vector.body, !llvm.loop !17

vec.epilog.middle.block:                          ; preds = %vec.epilog.vector.body
  br i1 %cmp.n100, label %._crit_edge.us, label %vec.epilog.scalar.ph.preheader

vec.epilog.scalar.ph.preheader:                   ; preds = %vec.epilog.iter.check, %vec.epilog.middle.block, %iter.check
  %indvars.iv45.ph = phi i64 [ %n.vec63, %vec.epilog.iter.check ], [ 0, %iter.check ], [ %n.vec86, %vec.epilog.middle.block ]
  br label %vec.epilog.scalar.ph

vec.epilog.scalar.ph:                             ; preds = %vec.epilog.scalar.ph.preheader, %vec.epilog.scalar.ph
  %indvars.iv45 = phi i64 [ %indvars.iv.next46, %vec.epilog.scalar.ph ], [ %indvars.iv45.ph, %vec.epilog.scalar.ph.preheader ]
  %87 = add nuw nsw i64 %indvars.iv45, %25
  %88 = getelementptr inbounds nuw float, ptr %0, i64 %87
  %89 = load float, ptr %88, align 4, !tbaa !6
  %90 = fdiv float %89, %6
  %91 = getelementptr inbounds nuw float, ptr %12, i64 %indvars.iv45
  %92 = load float, ptr %91, align 4, !tbaa !6
  %93 = fsub float %90, %92
  %94 = getelementptr inbounds nuw i32, ptr %2, i64 %indvars.iv45
  %95 = load i32, ptr %94, align 4, !tbaa !14
  %96 = icmp ne i64 %indvars.iv50, %indvars.iv45
  %97 = icmp eq i32 %27, %95
  %98 = and i1 %96, %97
  %99 = select i1 %98, float 0xC7847AE140000000, float 0.000000e+00
  %100 = fadd float %93, %99
  %101 = getelementptr inbounds nuw float, ptr %3, i64 %87
  store float %100, ptr %101, align 4, !tbaa !6
  %indvars.iv.next46 = add nuw nsw i64 %indvars.iv45, 1
  %exitcond49.not = icmp eq i64 %indvars.iv.next46, %23
  br i1 %exitcond49.not, label %._crit_edge.us, label %vec.epilog.scalar.ph, !llvm.loop !18

._crit_edge.us:                                   ; preds = %vec.epilog.scalar.ph, %vec.epilog.middle.block, %middle.block56
  %indvars.iv.next51 = add nuw nsw i64 %indvars.iv50, 1
  %exitcond54.not = icmp eq i64 %indvars.iv.next51, %wide.trip.count53
  br i1 %exitcond54.not, label %._crit_edge42, label %iter.check, !llvm.loop !19

.lr.ph:                                           ; preds = %.lr.ph.preheader102, %.lr.ph
  %indvars.iv = phi i64 [ %indvars.iv.next, %.lr.ph ], [ %indvars.iv.ph, %.lr.ph.preheader102 ]
  %102 = getelementptr inbounds nuw float, ptr %1, i64 %indvars.iv
  %103 = load float, ptr %102, align 4, !tbaa !6
  %104 = fcmp olt float %103, 0x3EB0C6F7A0000000
  %105 = fcmp ogt float %103, 1.000000e+00
  %.sroa.speculate.load.false.sroa.speculated.i = select i1 %105, float 1.000000e+00, float %103
  %106 = tail call float @llvm.log.f32(float %.sroa.speculate.load.false.sroa.speculated.i)
  %107 = select i1 %104, float 0xC02BA18AA0000000, float %106
  %108 = getelementptr inbounds nuw float, ptr %12, i64 %indvars.iv
  store float %107, ptr %108, align 4, !tbaa !6
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %.preheader37, label %.lr.ph, !llvm.loop !20

._crit_edge42:                                    ; preds = %._crit_edge.us, %.preheader37, %7
  tail call void @free(ptr noundef %12)
  ret void
}

; Function Attrs: mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite)
declare noalias noundef ptr @malloc(i64 noundef) local_unnamed_addr #1

; Function Attrs: mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite)
declare void @free(ptr allocptr nocapture noundef) local_unnamed_addr #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.log.f32(float) #3

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare <4 x float> @llvm.log.v4f32(<4 x float>) #4

attributes #0 = { mustprogress nounwind ssp uwtable(sync) "frame-pointer"="non-leaf" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="apple-m1" "target-features"="+aes,+altnzcv,+bti,+ccdp,+ccidx,+complxnum,+crc,+dit,+dotprod,+flagm,+fp-armv8,+fp16fml,+fptoint,+fullfp16,+jsconv,+lse,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+specrestrict,+ssbs,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8.5a,+v8a,+zcm,+zcz" }
attributes #1 = { mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite) "alloc-family"="malloc" "frame-pointer"="non-leaf" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="apple-m1" "target-features"="+aes,+altnzcv,+bti,+ccdp,+ccidx,+complxnum,+crc,+dit,+dotprod,+flagm,+fp-armv8,+fp16fml,+fptoint,+fullfp16,+jsconv,+lse,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+specrestrict,+ssbs,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8.5a,+v8a,+zcm,+zcz" }
attributes #2 = { mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite) "alloc-family"="malloc" "frame-pointer"="non-leaf" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="apple-m1" "target-features"="+aes,+altnzcv,+bti,+ccdp,+ccidx,+complxnum,+crc,+dit,+dotprod,+flagm,+fp-armv8,+fp16fml,+fptoint,+fullfp16,+jsconv,+lse,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+specrestrict,+ssbs,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8.5a,+v8a,+zcm,+zcz" }
attributes #3 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #5 = { allocsize(0) }

!llvm.module.flags = !{!0, !1, !2, !3, !4}
!llvm.ident = !{!5, !5}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 0]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 8, !"PIC Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 1}
!4 = !{i32 7, !"frame-pointer", i32 1}
!5 = !{!"Apple clang version 17.0.0 (clang-1700.3.19.1)"}
!6 = !{!7, !7, i64 0}
!7 = !{!"float", !8, i64 0}
!8 = !{!"omnipotent char", !9, i64 0}
!9 = !{!"Simple C++ TBAA"}
!10 = distinct !{!10, !11, !12, !13}
!11 = !{!"llvm.loop.mustprogress"}
!12 = !{!"llvm.loop.isvectorized", i32 1}
!13 = !{!"llvm.loop.unroll.runtime.disable"}
!14 = !{!15, !15, i64 0}
!15 = !{!"int", !8, i64 0}
!16 = distinct !{!16, !11, !12, !13}
!17 = distinct !{!17, !11, !12, !13}
!18 = distinct !{!18, !11, !12}
!19 = distinct !{!19, !11}
!20 = distinct !{!20, !11, !13, !12}
